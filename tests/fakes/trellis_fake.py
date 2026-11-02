"""Tiny CPU stand-in for the parts of TRELLIS the app calls (no GPU, no weights).

install(monkeypatch) puts fake ``trellis.utils.postprocessing_utils`` and
``trellis.utils.render_utils`` modules in sys.modules and makes
model.get_pipeline() return a FakePipeline that records its calls.
"""
import contextlib
import sys
import types

import numpy as np
import torch


class FakeMesh:
    """Like MeshExtractResult: Z-up vertex / face tensors (a box 0.4 x 0.3 x 1.0)."""

    def __init__(self):
        import trimesh

        m = trimesh.creation.box(extents=(0.4, 0.3, 1.0))
        self.vertices = torch.tensor(m.vertices, dtype=torch.float32)
        self.faces = torch.tensor(m.faces, dtype=torch.int64)


class FakeGaussian:
    def __init__(self):
        self.xyz = torch.zeros(4, 3)


class FakePipeline:
    sparse_structure_sampler_params = {"steps": 25, "cfg_strength": 7.5}
    slat_sampler_params = {"steps": 25, "cfg_strength": 3.0}

    def __init__(self):
        self.calls = []

    def to(self, device):
        self.calls.append(("to", device))

    def preprocess_image(self, im):
        return im

    def get_cond(self, images):
        self.calls.append(("get_cond", len(images)))
        return {"cond": torch.zeros(len(images), 2), "neg_cond": torch.zeros(len(images), 2)}

    @contextlib.contextmanager
    def inject_sampler_multi_image(self, name, n, steps, mode="stochastic"):
        if mode not in ("stochastic", "multidiffusion"):
            raise ValueError(mode)
        self.calls.append(("inject", name, n, steps, mode))
        yield

    def sample_sparse_structure(self, cond, num_samples=1, params=None):
        self.calls.append(("ss", len(cond["cond"]), len(cond["neg_cond"])))
        return "coords"

    def sample_slat(self, cond, coords, params=None):
        self.calls.append(("slat",))
        return "slat"

    def decode_slat(self, slat, formats):
        self.calls.append(("decode", tuple(formats)))
        out = {"mesh": [FakeMesh()]}
        if "gaussian" in formats:
            out["gaussian"] = [FakeGaussian()]
        return out


RENDER_CALLS = []


def _render_frames(sample, extrinsics, intrinsics, options=None, verbose=True, **kw):
    options = options or {}
    res = options.get("resolution", 512)
    kind = "normal" if hasattr(sample, "vertices") else "color"
    RENDER_CALLS.append(dict(kind=kind, n=len(extrinsics), resolution=res, bg=options.get("bg_color")))
    frames = []
    bg = options.get("bg_color") or (0, 0, 0)
    for e in extrinsics:
        f = np.zeros((res, res, 3), np.uint8)
        if kind == "color":  # the Gaussian renderer paints bg_color (0-1)
            f[:] = np.round(np.asarray(bg, float) * 255).astype(np.uint8)
        x = res // 4 + (e[1] * 3) % (res // 4) if isinstance(e, tuple) else res // 4
        f[res // 4: 3 * res // 4, x: x + res // 2] = (200, 120, 60) if kind == "color" else (128, 128, 255)
        frames.append(f)
    return {kind: frames}


def _cams(yaws, pitch, r, fov):
    n = len(yaws) if isinstance(yaws, list) else 1
    return [("e", i) for i in range(n)], [("i", i) for i in range(n)]


def install(monkeypatch):
    from app.backend import model

    pu = types.ModuleType("trellis.utils.postprocessing_utils")
    pu.postprocess_mesh = lambda v, f, **kw: (v, f)
    ru = types.ModuleType("trellis.utils.render_utils")
    ru.render_frames = _render_frames
    ru.yaw_pitch_r_fov_to_extrinsics_intrinsics = _cams
    utils = types.ModuleType("trellis.utils")
    utils.postprocessing_utils, utils.render_utils = pu, ru
    root = types.ModuleType("trellis")
    root.utils = utils
    for name, mod in (("trellis", root), ("trellis.utils", utils), ("trellis.utils.postprocessing_utils", pu),
                      ("trellis.utils.render_utils", ru)):
        monkeypatch.setitem(sys.modules, name, mod)
    pipe = FakePipeline()
    monkeypatch.setattr(model, "get_pipeline", lambda device="cuda": pipe)
    RENDER_CALLS.clear()
    return pipe
