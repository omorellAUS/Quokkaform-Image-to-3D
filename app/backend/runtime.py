"""
GPU memory housekeeping shared by the UI, the API and the TRELLIS wrapper.

Only the cached TRELLIS pipeline (model.get_pipeline) should stay on the
GPU between generations. Everything a run creates (conditioning, latents,
Gaussians, meshes, rendered views, bake buffers) is dropped and the CUDA
cache emptied after every run, including failed ones, so the next run
starts with the same free VRAM as the first. On Windows a nearly full GPU
does not fail fast: the driver spills into shared system memory and every
step becomes many times slower.
"""

import contextlib
import gc
import threading
import time
import traceback
from typing import Callable, List, Optional, Tuple


def free_cuda() -> None:
    """Collect garbage and return cached CUDA blocks to the driver."""
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if not torch.cuda.is_available():
        return
    try:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    except RuntimeError as e:  # e.g. the GPU is in an error state after a crash
        print(f"[gpu] could not free CUDA memory: {e}")


def release_exception(exc: BaseException) -> None:
    """Drop the frame locals an exception keeps alive, then free CUDA memory.

    A traceback references every frame between the raise and the handler,
    and those frames keep their CUDA tensors (latents, Gaussians, bake
    buffers) alive for as long as the exception object exists. Call this
    in an except block once the traceback has been printed.
    """
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if exc.__traceback__ is not None:
            traceback.clear_frames(exc.__traceback__)
        exc = exc.__cause__ or exc.__context__
    free_cuda()


# --------------------------------------------------------------------------
# Per-stage timing, peak VRAM and progress

STAGE_WARN_SECONDS = 120.0
_SPILL_HINT = (
    "VRAM is nearly full ({free} free of {total}), so Windows may be spilling into shared GPU memory "
    "(Task Manager > Performance > GPU: 'Shared GPU memory' rising). The run "
    "is not stopped; Texture bake 'Fast' or 'None' or a smaller Texture size uses less VRAM."
)
_GPU_BUSY_HINT = (
    "VRAM is not full ({free} free of {total}), so this is not a VRAM spill; the GPU is still "
    "working (higher step counts and detailed models take longer). The run is not stopped."
)
_CPU_HINT = (
    "This stage runs on the CPU and does not use VRAM: background removal (BiRefNet ~10-20 s per "
    "photo), a first-use model download (can take minutes on a slow connection), or file export. "
    "The run is not stopped."
)


def free_vram_bytes() -> Optional[int]:
    """Free VRAM as the driver sees it (torch.cuda.mem_get_info), None without CUDA."""
    torch = _cuda()
    if torch is None:
        return None
    try:
        return int(torch.cuda.mem_get_info()[0])
    except RuntimeError:
        return None


def slow_stage_hint(kind: str = "gpu") -> str:
    """Watchdog advice that fits the stage: never blame VRAM for CPU work."""
    if kind != "gpu":
        return _CPU_HINT
    torch = _cuda()
    if torch is None:
        return "No CUDA device: everything runs on the CPU and is slow. The run is not stopped."
    try:
        free, total = torch.cuda.mem_get_info()
    except RuntimeError:
        return _GPU_BUSY_HINT.format(free="?", total="?")
    hint = _SPILL_HINT if free < 0.08 * total else _GPU_BUSY_HINT
    return hint.format(free=_gb(free), total=_gb(total))


def _cuda():
    try:
        import torch
    except ImportError:
        return None
    return torch if torch.cuda.is_available() else None


def _gb(n_bytes: float) -> str:
    return f"{n_bytes / 1024 ** 3:.1f} GB"


class Cancelled(Exception):
    """The user cancelled (batch mode); raised at the next stage boundary."""


class StageTimer:
    """Times named stages, logs them to the console and reports progress.

    progress: optional callable(fraction or None, description), e.g. a
    wrapper around gr.Progress. A watchdog thread prints a warning every
    warn_after seconds while a stage is still running; it never interrupts
    the stage. should_stop: optional callable; when it returns True a new
    stage raises Cancelled instead of starting.
    """

    def __init__(self, progress: Optional[Callable] = None,
                 warn_after: Optional[float] = None, log: Callable = print,
                 should_stop: Optional[Callable[[], bool]] = None):
        self.should_stop = should_stop
        self.progress = progress
        self.warn_after = STAGE_WARN_SECONDS if warn_after is None else warn_after
        self.log = log
        self.stages: List[Tuple[str, float, bool]] = []
        self.notes: List[str] = []  # extra lines for the info box (e.g. a reduced video)
        self._start = time.perf_counter()
        torch = _cuda()
        if torch is not None:
            torch.cuda.reset_peak_memory_stats()

    def _peak(self) -> str:
        torch = _cuda()
        return f", peak VRAM {_gb(torch.cuda.max_memory_allocated())}" if torch is not None else ""

    @contextlib.contextmanager
    def stage(self, name: str, fraction: Optional[float] = None, kind: str = "gpu"):
        """kind: 'gpu' (default) or 'cpu' (CPU work, downloads, file I/O); picks the
        watchdog hint so a slow CPU stage is not blamed on VRAM."""
        if self.should_stop is not None and self.should_stop():
            raise Cancelled(f"Cancelled before '{name}'.")
        if self.progress is not None:
            try:
                self.progress(fraction, name)
            except Exception:  # progress is cosmetic; never fail a run for it
                pass
        self.log(f"[stage] {name} ...", flush=True)
        stop = threading.Event()

        def watchdog():
            waited = 0.0
            while not stop.wait(self.warn_after):
                waited += self.warn_after
                self.log(f"[stage] WARNING: '{name}' still running after {waited:.0f} s. {slow_stage_hint(kind)}",
                         flush=True)

        threading.Thread(target=watchdog, daemon=True, name=f"watchdog:{name}").start()
        t0 = time.perf_counter()
        ok = False
        try:
            yield
            ok = True
        finally:
            torch = _cuda()
            if torch is not None:
                try:
                    torch.cuda.synchronize()  # time the GPU work, not just the launch
                except RuntimeError:
                    pass
            stop.set()
            dt = time.perf_counter() - t0
            self.stages.append((name, dt, ok))
            self.log(f"[stage] {name}: {dt:.1f} s{'' if ok else ' (FAILED)'}{self._peak()}", flush=True)

    def summary(self, vram: bool = True) -> str:
        """Multi-line text for the Export info box."""
        total = time.perf_counter() - self._start
        lines = ["Timings: " + ", ".join(f"{n} {dt:.1f} s" + ("" if ok else " (failed)")
                                         for n, dt, ok in self.stages) + f"; total {total:.1f} s"]
        if self.stages:
            name, dt, _ = max(self.stages, key=lambda s: s[1])
            lines.append(f"Slowest stage: {name} ({dt:.1f} s)")
        lines += [f"Note: {n}" for n in self.notes]
        torch = _cuda()
        if vram and torch is not None:
            total_mem = torch.cuda.get_device_properties(0).total_memory
            lines.append(
                f"Peak VRAM: {_gb(torch.cuda.max_memory_allocated())} allocated, "
                f"{_gb(torch.cuda.max_memory_reserved())} reserved of {_gb(total_mem)}; "
                f"{_gb(torch.cuda.memory_allocated())} still allocated after clean-up (cached TRELLIS models)"
            )
        elif vram:
            lines.append("Peak VRAM: n/a (no CUDA device)")
        return "\n".join(lines)
