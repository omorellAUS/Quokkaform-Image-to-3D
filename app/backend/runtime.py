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

import gc
import traceback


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
