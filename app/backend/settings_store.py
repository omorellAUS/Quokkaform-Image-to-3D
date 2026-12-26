"""
Remember the last used settings between sessions.

The settings (generation, background, export incl. flatten base, size in
mm, triangle count, video toggle and length, auto-select, outputs folder)
are saved as JSON when they are used (Generate, Batch, Re-export, Preview)
and loaded into the UI every time the page opens. 'Reset to defaults'
restores DEFAULTS and saves them.

Location: IMG3D_CONFIG_DIR if set, else %APPDATA%\\QuokkaForm on Windows,
else ~/.quokkaform; file settings.json. Settings saved by older versions
(%APPDATA%\\Image-to-3D, ~/.image-to-3d) are read when the new file does not
exist yet; the next save writes the new location (the old file is left alone). Unknown keys are ignored and a
missing, damaged or out-of-range value falls back to its default, so an old
or hand-edited file can never stop the app from starting.
"""

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from .colours import parse_colour
from .background import BG_MODELS, DEFAULT_BG_MODEL, DEFAULT_TOLERANCE
from .texturing import DEFAULT_TEXTURE_MODE, TEXTURE_MODES

VERSION = 1
FILENAME = "settings.json"


def _num(lo, hi, integer=False) -> Callable[[Any], Any]:
    def check(v):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError("not a number")
        if not lo <= v <= hi:
            raise ValueError("out of range")
        return int(round(v)) if integer else float(v)
    return check


def _clamped(lo, hi) -> Callable[[Any], Any]:
    """Integer clamped into lo..hi (instead of falling back to the default)."""
    def check(v):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError("not a number")
        return int(min(hi, max(lo, round(v))))
    return check


def _fclamped(lo, hi) -> Callable[[Any], Any]:
    """Float clamped into lo..hi."""
    def check(v):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v:
            raise ValueError("not a number")
        return float(min(hi, max(lo, float(v))))
    return check


def _choice(*choices) -> Callable[[Any], Any]:
    def check(v):
        if v not in choices:
            raise ValueError("unknown choice")
        return v
    return check


def _bool(v):
    if not isinstance(v, bool):
        raise ValueError("not a bool")
    return v


def _colour(v):
    if not isinstance(v, str):
        raise ValueError("not a colour")
    r, g, b = parse_colour(v)
    return f"#{r:02x}{g:02x}{b:02x}"


def _text(v):
    if not isinstance(v, str) or len(v) > 1000:
        raise ValueError("not a string")
    return v.strip()


# key -> (default, validator). Keys match the UI component names in main.py.
SCHEMA: Dict[str, tuple] = {
    "multi_image_mode": ("stochastic", _choice("stochastic", "multidiffusion")),
    "quality_preset": ("standard", _choice("draft", "standard", "high")),
    "remove_bg": (True, _bool),
    "bg_model": (DEFAULT_BG_MODEL, _choice(*BG_MODELS)),
    "clean_mask": (True, _bool),
    "remove_enclosed": (True, _bool),
    "bg_tolerance": (DEFAULT_TOLERANCE, _num(0, 100, True)),
    "auto_select": (False, _bool),
    "cleanup": (False, _bool),                # AI Cleanup (off by default)
    "cleanup_color": (True, _bool),
    "cleanup_shadows": (True, _bool),
    "cleanup_feather": (True, _bool),
    "feather_px": (2, _num(0, 10, True)),
    "seed": (42, _num(0, 2 ** 31 - 1, True)),
    "ss_steps": (25, _num(1, 50, True)),
    "ss_cfg": (5.0, _num(0.0, 10.0)),
    "slat_steps": (25, _num(1, 50, True)),
    "slat_cfg": (5.0, _num(0.0, 10.0)),
    "simplify": (0.95, _num(0.5, 0.98)),
    "texture_size": (1024, _choice(512, 1024, 1536, 2048)),
    "texture_mode": (DEFAULT_TEXTURE_MODE, _choice(*TEXTURE_MODES)),
    "target_faces": (0, _num(0, 500000, True)),
    "export_quads": (False, _bool),
    "quad_faces": (20000, _clamped(200, 100000)),  # CAD quad OBJ target, clamped
    "quad_align": (True, _bool),                   # quad edges on creases / sharp edges
    "quad_feature_angle": (30.0, _fclamped(5.0, 90.0)),   # degrees: dihedral above this = crease
    "quad_group_flat": (True, _bool),              # flat faces as OBJ groups (region growing)
    "quad_flat_angle": (5.0, _fclamped(0.5, 30.0)),       # degrees: normal spread inside a flat face
    "quad_adaptive": (True, _bool),                # coarser quads on flat faces, finer on curved
    "cad_nurbs": (False, _bool),                   # NURBS / planar faces as .3dm (rhino3dm)
    "nurbs_tolerance": (0.2, _fclamped(0.01, 5.0)),       # mm, wanted max deviation of the fit
    "nurbs_spacing": (5.0, _fclamped(0.5, 50.0)),         # mm between NURBS control points (start)
    "hard_surface": (False, _bool),                # sharpen.py: flat panels + crisp edges (STL/OBJ/PLY/quads)
    "hard_surface_strength": (0.5, _fclamped(0.0, 1.0)),
    "render_video": (False, _bool),
    "video_seconds": (12, _num(4, 15, True)),
    "video_resolution": (512, _choice(256, 384, 512, 768, 1024)),
    "video_bg": ("#000000", _colour),
    "video_mode": ("both", _choice("both", "colour", "normal")),
    "video_gif": (False, _bool),
    "target_size_mm": (100.0, _num(0, 100000)),
    "size_axis": ("z", _choice("longest", "x", "y", "z")),   # Height by default (Expert)
    "scale_mode": ("measure", _choice("measure", "turntable")),
    "turntable_mm": (0.0, _num(0, 5000)),             # turntable diameter, 0 = not set
    "known_height_mm": (0.0, _num(0, 100000)),        # optional, with the turntable reference
    "flatten": (False, _bool),
    "cut_mm": (1.0, _num(0.1, 1000)),
    "output_dir": ("", _text),        # "" = default (Documents/QuokkaForm/outputs)
    "save_history": (True, _bool),
}
KEYS = list(SCHEMA)
DEFAULTS = {k: d for k, (d, _) in SCHEMA.items()}


APP_DIR_NAME = "QuokkaForm"
LEGACY_DIR_NAME = "Image-to-3D"  # before the QuokkaForm name


def config_dir() -> Path:
    env = os.environ.get("IMG3D_CONFIG_DIR")
    if env:
        return Path(env)
    if sys.platform.startswith("win") and os.environ.get("APPDATA"):
        return Path(os.environ["APPDATA"]) / APP_DIR_NAME
    return Path.home() / ".quokkaform"


def legacy_config_dir() -> Optional[Path]:
    """Where older versions kept settings.json (None with IMG3D_CONFIG_DIR)."""
    if os.environ.get("IMG3D_CONFIG_DIR"):
        return None
    if sys.platform.startswith("win") and os.environ.get("APPDATA"):
        return Path(os.environ["APPDATA"]) / LEGACY_DIR_NAME
    return Path.home() / ".image-to-3d"


def settings_path() -> Path:
    return config_dir() / FILENAME


def _read_path() -> Path:
    """The file to read: the new one, else the old Image-to-3D one if present."""
    p = settings_path()
    if p.is_file():
        return p
    old = legacy_config_dir()
    if old is not None and (old / FILENAME).is_file():
        return old / FILENAME
    return p


def validate(values: Dict[str, Any], log: Optional[Callable] = None) -> Dict[str, Any]:
    """Defaults merged with the valid entries of `values`."""
    out = dict(DEFAULTS)
    for k, v in (values or {}).items():
        if k not in SCHEMA:
            continue
        try:
            out[k] = SCHEMA[k][1](v)
        except (ValueError, TypeError) as e:
            if log:
                from . import llm_assist as _llm_assist
                log(_llm_assist.redact_secrets(f"[settings] ignoring {k}={v!r} ({e}); using the default {DEFAULTS[k]!r}"))
    return out


def load(log: Callable = print) -> Dict[str, Any]:
    """Saved settings (defaults for anything missing or invalid)."""
    p = _read_path()
    if not p.is_file():
        return dict(DEFAULTS)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("not a JSON object")
    except (OSError, ValueError) as e:
        log(f"[settings] could not read {p} ({e}); using defaults")
        return dict(DEFAULTS)
    return validate(data.get("settings", data), log)


def save(values: Dict[str, Any], log: Callable = print) -> Optional[Path]:
    """Validate and write atomically; returns the path (None if it could not be written)."""
    clean = validate(values, log)
    p = settings_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix="settings_", suffix=".tmp", dir=p.parent)
        payload: Dict[str, Any] = {"version": VERSION, "settings": clean}
        if p.is_file():
            try:
                existing = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(existing, dict) and isinstance(existing.get("llm_assist"), dict):
                    payload["llm_assist"] = existing["llm_assist"]
            except (OSError, ValueError):
                pass
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, p)
    except OSError as e:
        log(f"[settings] could not save {p}: {e}")
        return None
    return p


def reset(log: Callable = print) -> Dict[str, Any]:
    save(DEFAULTS, log)
    return dict(DEFAULTS)
