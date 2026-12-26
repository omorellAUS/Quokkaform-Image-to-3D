"""
Plain-language error messages for the UI (gr.Error) and the API.

friendly_message(exc) turns the usual failures into one or two sentences
a non-programmer can act on: CUDA out of memory (with setting suggestions
based on what was used), no NVIDIA GPU / CPU-only PyTorch, a driver too
old for CUDA 12.4, a GPU too old for flash-attn, a failed or interrupted
model download (retry advice), a corrupt downloaded file, a bad image,
a full disk, and system RAM running out. Anything else keeps its original
text. The full traceback always goes to the console.
"""

import errno
from typing import Optional

from . import paths

# CUDA 12.4 needs at least these NVIDIA driver versions (CUDA 12.4 release notes).
MIN_DRIVER = {"win32": (551, 61), "linux": (550, 54, 14)}
MIN_DRIVER_TEXT = "551.61 (Windows) / 550.54 (Linux)"

CONSOLE = paths.details_hint()  # console window (start.bat) or log file (installed app)


def _chain(exc: BaseException):
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ or exc.__context__


def _text(exc: BaseException) -> str:
    return " | ".join(f"{type(e).__name__}: {e}" for e in _chain(exc)).lower()


def _any(text: str, *needles: str) -> bool:
    return any(n.lower() in text for n in needles)


def is_cuda_oom(exc: BaseException) -> bool:
    for e in _chain(exc):
        if type(e).__name__ == "OutOfMemoryError":
            return True
    t = _text(exc)
    return _any(t, "cuda out of memory", "cuda error: out of memory", "cublas_status_alloc_failed",
                "cudnn_status_alloc_failed", "out of memory (simulated)") or (
        "out of memory" in t and "cpu" not in t and "defaultcpuallocator" not in t)


def oom_advice(settings: Optional[dict] = None) -> str:
    """Setting suggestions for a CUDA out-of-memory error, cheapest first."""
    s = settings or {}
    tips = []
    if s.get("texture_mode", "fast") == "quality":
        tips.append("set Texture bake to Fast (Quality needs about 4 GB more)")
    elif s.get("texture_mode") != "none":
        tips.append("set Texture bake to None if you only need the STL")
    if int(s.get("texture_size", 1024) or 1024) > 1024:
        tips.append("use Texture size 1024 or 512")
    if s.get("render_video"):
        tips.append("untick Render 360° video")
    if s.get("n_images", 1) > 1:
        tips.append("use fewer photos" + (" or the Stochastic mode" if s.get("multi_image_mode") == "multidiffusion" else ""))
    tips.append("close other programs that use the graphics card (games, video editors, other AI apps, "
                "browser tabs with 3D content)")
    tips.append("restart QuokkaForm if it keeps happening")
    return "Try: " + "; ".join(tips) + "."


def classify(exc: BaseException) -> str:
    """Short category name: input, oom, ram, no_cuda, old_driver, old_gpu, download, corrupt, image,
    disk, cancelled or other."""
    names = {type(e).__name__ for e in _chain(exc)}
    t = _text(exc)
    if "Cancelled" in names:
        return "cancelled"
    if names & {"ScaleError", "InputError"}:
        return "input"
    if is_cuda_oom(exc):
        return "oom"
    if "MemoryError" in names or _any(t, "defaultcpuallocator: can't allocate", "not enough memory",
                                      "bad allocation", "failed to allocate memory"):
        return "ram"
    if _any(t, "driver version is insufficient", "nvidia driver on your system is too old",
            "cuda driver version is insufficient"):
        return "old_driver"
    if _any(t, "torch not compiled with cuda", "no cuda gpus are available", "found no nvidia driver",
            "cuda driver initialization failed", "no nvidia gpu", "cuda is not available",
            "cudagetdevicecount", "nvml"):
        return "no_cuda"
    if _any(t, "no kernel image is available", "flashattention only supports ampere",
            "only supports ampere gpus", "cuda capability sm_"):
        return "old_gpu"
    if _any(t, "pytorchstreamreader failed", "invalid load key", "error while deserializing header",
            "safetensorerror", "headertoolarge", "unexpected eof", "invalid_protobuf", "protobuf parsing failed",
            "hash mismatch", "md5 hash", "sha256 hash", "file is not a zip file", "corrupt", "incomplete"):
        return "corrupt"
    if names & {"ConnectionError", "ReadTimeout", "ConnectTimeout", "Timeout", "ChunkedEncodingError",
                "URLError", "HTTPError", "LocalEntryNotFoundError", "HfHubHTTPError", "IncompleteRead",
                "RemoteDisconnected", "SSLError", "ProxyError", "ContentTooShortError", "socket.timeout",
                "TimeoutError", "OfflineModeIsEnabled", "RepositoryNotFoundError"} or _any(
            t, "max retries exceeded", "getaddrinfo failed", "name or service not known", "connection aborted",
            "connection reset", "connection refused", "temporary failure in name resolution",
            "outgoing traffic has been disabled", "couldn't connect", "failed to establish a new connection",
            "read timed out", "http error", "404 client error", "503 server error"):
        return "download"
    if names & {"UnidentifiedImageError", "DecompressionBombError"} or _any(
            t, "cannot identify image file", "image file is truncated", "left nothing of the object",
            "the object selection is empty", "broken data stream", "image is too small"):
        return "image"
    for e in _chain(exc):
        if isinstance(e, OSError) and e.errno == errno.ENOSPC:
            return "disk"
    if _any(t, "no space left on device", "not enough space on the disk", "disk full"):
        return "disk"
    return "other"


def friendly_message(exc: BaseException, action: str = "Generation", settings: Optional[dict] = None) -> str:
    """One readable message for exc (for gr.Error / HTTP detail)."""
    kind = classify(exc)
    raw = f"{type(exc).__name__}: {exc}"
    if kind == "cancelled":
        return f"{action} cancelled."
    if kind == "input":  # already written for the user (scale.ScaleError, views.InputError)
        return f"{action} stopped before TRELLIS ran: {exc}"
    if kind == "oom":
        return (f"{action} failed: the graphics card ran out of memory (VRAM). " + oom_advice(settings)
                + f" {CONSOLE}")
    if kind == "ram":
        return (f"{action} failed: the computer ran out of system memory (RAM). Close other programs; "
                "BiRefNet background removal needs about 6-7 GB, so on a 16 GB PC pick IS-Net or U2-Net "
                f"under Background removal. {CONSOLE}")
    if kind == "old_driver":
        return (f"{action} failed: the NVIDIA graphics driver is too old for CUDA 12.4. Install driver "
                f"{MIN_DRIVER_TEXT} or newer from https://www.nvidia.com/drivers (or the NVIDIA App), "
                f"restart the PC and try again. {CONSOLE}")
    if kind == "no_cuda":
        return (f"{action} failed: no usable NVIDIA GPU was found (CUDA is not available). QuokkaForm needs an "
                "NVIDIA graphics card with an up-to-date driver. If you have one, update the driver from "
                "https://www.nvidia.com/drivers; if the console says PyTorch is a CPU-only build, run "
                f"{paths.repair_command()}. {CONSOLE}")
    if kind == "old_gpu":
        return (f"{action} failed: this graphics card is too old for a GPU feature in use (flash-attn needs an "
                "RTX 30xx or newer). Close QuokkaForm, set ATTN_BACKEND=sdpa (PyTorch's built-in attention) and start again. "
                f"{CONSOLE}")
    if kind == "corrupt":
        return (f"{action} failed: a downloaded model file is damaged (probably an interrupted download). "
                f"Run {paths.download_command()} (or Setup > Download models) to repair it; if that does not "
                "help, delete the file named in the console and download again. " + CONSOLE)
    if kind == "download":
        return (f"{action} failed: a model download did not complete ({_short(raw)}). Check the internet "
                "connection and try again: finished files are kept and the download continues where it "
                f"stopped. You can also download everything up front with {paths.download_command()} "
                f"or Setup > Download models. {CONSOLE}")
    if kind == "image":
        return (f"{action} failed: the image could not be used ({_short(raw)}). Use a normal JPG or PNG photo "
                "(at least 64 px) of a single object; if the background removal left nothing, try another "
                "Background model, untick Remove background, or select the object with clicks. " + CONSOLE)
    if kind == "disk":
        return (f"{action} failed: the disk is full. Free some space (models need about 5 GB, each run a "
                f"few MB to 100 MB in the outputs folder) and try again. {CONSOLE}")
    return f"{action} failed: {raw}. {CONSOLE}"


def _short(text: str, n: int = 160) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 3] + "..."


def check_image(image, label: str = "The image") -> None:
    """Raise ValueError with a readable message for unusable input images."""
    if image is None:
        raise ValueError(f"{label} is missing: upload an image first.")
    w, h = getattr(image, "size", (0, 0))
    if min(w, h) < 64:
        raise ValueError(f"{label} is too small ({w} x {h} px): the image is too small, use at least 64 px "
                         "(ideally 512 px or more).")
    if w * h > 80_000_000:
        raise ValueError(f"{label} is very large ({w} x {h} px): please use a photo under 80 megapixels.")
