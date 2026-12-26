"""
Startup environment check: Python, PyTorch/CUDA, GPU, driver, RAM, disk.

environment_report() never raises; it returns a dict with the facts and a
list of problems ("error" = generation will not work, "warning" = it may be
slow or run out of memory). format_report() renders it as Markdown for the
UI, log_report() prints it to the console at startup.
"""

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

from . import paths
from .errors import MIN_DRIVER, MIN_DRIVER_TEXT

RECOMMENDED_VRAM_GB = 12
RECOMMENDED_RAM_GB = 16


def _version_tuple(v: str) -> Tuple[int, ...]:
    out = []
    for part in str(v).strip().split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        if not digits:
            break
        out.append(int(digits))
    return tuple(out)


def driver_too_old(version: str, plat: str = sys.platform) -> bool:
    need = MIN_DRIVER.get("win32" if plat.startswith("win") else "linux")
    have = _version_tuple(version)
    return bool(need and have) and have < need


def _nvidia_smi() -> Optional[dict]:
    exe = shutil.which("nvidia-smi")
    if exe is None and sys.platform.startswith("win"):
        cand = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
        exe = str(cand) if cand.exists() else None
    if exe is None:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    name, driver, mem = [x.strip() for x in out.stdout.strip().splitlines()[0].split(",")[:3]]
    try:
        mem_gb = float(mem) / 1024
    except ValueError:
        mem_gb = None
    return {"name": name, "driver": driver, "vram_gb": mem_gb}


def _ram_gb() -> Optional[float]:
    try:
        if sys.platform.startswith("win"):
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]

            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            return st.ullTotalPhys / 1024 ** 3
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3
    except Exception:
        return None


def _disk_free_gb(path: Path) -> Optional[float]:
    p = Path(path)
    while not p.exists() and p.parent != p:
        p = p.parent
    try:
        return shutil.disk_usage(p).free / 1024 ** 3
    except OSError:
        return None


def environment_report(models_missing_mb: float = 0.0, model_dir: Optional[Path] = None) -> dict:
    """Facts + problems. models_missing_mb: size still to download (download_models.status)."""
    r = {
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
        "torch": None, "torch_cuda": None, "cuda_available": False,
        "gpu": None, "vram_gb": None, "capability": None, "driver": None,
        "ram_gb": _ram_gb(), "disk_free_gb": None, "attn_backend": os.environ.get("ATTN_BACKEND", "flash_attn"),
        "problems": [],
    }
    problems: List[Tuple[str, str]] = r["problems"]
    if sys.version_info[:2] != (3, 10):
        problems.append(("warning", f"Python {r['python']}: QuokkaForm is built for Python 3.10 (the prebuilt "
                                    "flash-attn / kaolin wheels are cp310)."))
    try:
        import torch

        r["torch"] = torch.__version__
        r["torch_cuda"] = torch.version.cuda
        r["cuda_available"] = bool(torch.cuda.is_available())
        if r["cuda_available"]:
            p = torch.cuda.get_device_properties(0)
            r["gpu"], r["vram_gb"] = p.name, p.total_memory / 1024 ** 3
            r["capability"] = f"{p.major}.{p.minor}"
    except Exception as e:  # broken torch install
        problems.append(("error", f"PyTorch could not be loaded ({type(e).__name__}: {e}). Run "
                                  f"{paths.repair_command()}."))
    smi = _nvidia_smi()
    if smi:
        r["driver"] = smi["driver"]
        r["gpu"] = r["gpu"] or smi["name"]
        r["vram_gb"] = r["vram_gb"] or smi["vram_gb"]
    if r["torch"] and not r["torch_cuda"]:
        problems.append(("error", f"PyTorch is a CPU-only build, so TRELLIS cannot run. Run {paths.repair_command()} "
                                  "to install the CUDA 12.4 build."))
    elif r["torch"] and not r["cuda_available"]:
        if smi is None:
            problems.append(("error", "No NVIDIA GPU / driver found (CUDA is not available). QuokkaForm needs an "
                                      "NVIDIA graphics card (12 GB VRAM recommended) with a current driver."))
        else:
            problems.append(("error", f"An NVIDIA GPU ({smi['name']}, driver {smi['driver']}) was found but CUDA "
                                      "is not available to PyTorch. Update the driver and restart the PC."))
    if r["driver"] and driver_too_old(r["driver"]):
        problems.append(("error", f"NVIDIA driver {r['driver']} is too old for CUDA 12.4: install "
                                  f"{MIN_DRIVER_TEXT} or newer from https://www.nvidia.com/drivers."))
    if r["vram_gb"] is not None and r["vram_gb"] < RECOMMENDED_VRAM_GB - 0.5:
        problems.append(("warning", f"The GPU has {r['vram_gb']:.0f} GB of VRAM; {RECOMMENDED_VRAM_GB} GB or more "
                                    "is recommended. Use Texture bake Fast or None and Texture size 1024 or less; "
                                    "generation may be slow or run out of memory."))
    if r["capability"] and _version_tuple(r["capability"]) < (8, 0) and r["attn_backend"] == "flash_attn":
        problems.append(("warning", f"This GPU (compute capability {r['capability']}) is older than RTX 30xx: "
                                    "flash-attn does not run on it; QuokkaForm uses PyTorch sdpa instead (slower, same result)."))
    if r["ram_gb"] is not None and r["ram_gb"] < RECOMMENDED_RAM_GB - 0.5:
        problems.append(("warning", f"{r['ram_gb']:.0f} GB of system RAM: BiRefNet background removal needs about "
                                    "6-7 GB; pick IS-Net or U2-Net if the PC runs out of memory."))
    if model_dir is not None:
        r["disk_free_gb"] = _disk_free_gb(model_dir)
        need_gb = models_missing_mb / 1024 + 1.0
        if models_missing_mb and r["disk_free_gb"] is not None and r["disk_free_gb"] < need_gb:
            problems.append(("error", f"Only {r['disk_free_gb']:.1f} GB free on the disk with the model cache; the "
                                      f"missing models need about {need_gb:.1f} GB."))
    return r


def has_errors(report: dict) -> bool:
    return any(level == "error" for level, _ in report["problems"])


def format_report(r: dict) -> str:
    gpu = r["gpu"] or "none found"
    if r["vram_gb"]:
        gpu += f", {r['vram_gb']:.0f} GB VRAM"
    lines = [
        f"- **GPU:** {gpu}" + (f" (compute capability {r['capability']})" if r["capability"] else ""),
        f"- **NVIDIA driver:** {r['driver'] or 'not found'}",
        f"- **PyTorch:** {r['torch'] or 'not installed'}"
        + (f", CUDA {r['torch_cuda']}" if r["torch_cuda"] else "")
        + f", CUDA available: {'yes' if r['cuda_available'] else 'no'}",
        f"- **Python:** {r['python']} on {r['os']}",
        f"- **System RAM:** {r['ram_gb']:.0f} GB" if r["ram_gb"] else "- **System RAM:** unknown",
        f"- **Attention backend:** {r['attn_backend']}",
    ]
    if r.get("disk_free_gb") is not None:
        lines.append(f"- **Free disk (model cache):** {r['disk_free_gb']:.0f} GB")
    if r["problems"]:
        lines.append("")
        for level, text in r["problems"]:
            lines.append(f"- {'❌ **Problem:**' if level == 'error' else '⚠️ **Warning:**'} {text}")
    else:
        lines += ["", "- ✅ No problems found."]
    return "\n".join(lines)


def log_report(r: dict, log=print) -> None:
    log("[env] " + " | ".join(
        f"{k}={r[k]}" for k in ("python", "os", "torch", "torch_cuda", "cuda_available", "gpu", "driver", "attn_backend")))
    if r["vram_gb"]:
        log(f"[env] VRAM {r['vram_gb']:.1f} GB" + (f", RAM {r['ram_gb']:.1f} GB" if r["ram_gb"] else ""))
    for level, text in r["problems"]:
        log(f"[env] {level.upper()}: {text}")
