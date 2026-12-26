"""
AI Settings Assistant (LLM) for QuokkaForm.

Scans uploaded photo(s) and recommends Image-to-3D settings with a plain-English
explanation and practical tips. Supports six providers with zero extra pip
dependencies (Python stdlib + PIL + NumPy):

- offline: Fast built-in local image analysis (0 extra VRAM, works out of the box)
- ollama:  Local Ollama vision model (sends keep_alive=0 to free VRAM before TRELLIS)
- grok:    xAI Grok API (OpenAI-compatible vision)
- openai:  OpenAI ChatGPT API
- claude:  Anthropic Claude Messages API
- gemini:  Google Gemini generateContent API

Assistant configuration (including per-provider API keys) is stored locally in
QuokkaForm's settings.json (%APPDATA%\\QuokkaForm\\settings.json on Windows,
~/.quokkaform/settings.json on POSIX, or $IMG3D_CONFIG_DIR/settings.json).
API keys are never logged, printed, or included in formatted output.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from . import settings_store
from .background import BG_MODELS, DEFAULT_BG_MODEL
from .cad_quads import QUAD_MAX, QUAD_MIN

# ---- Providers & workflow goals ----

PROVIDERS: Dict[str, str] = {
    "offline": "Offline (built-in)",
    "ollama": "Local Ollama",
    "grok": "Grok (xAI)",
    "openai": "ChatGPT (OpenAI)",
    "claude": "Claude (Anthropic)",
    "gemini": "Gemini (Google)",
}
PROVIDER_CHOICES: List[Tuple[str, str]] = [(label, key) for key, label in PROVIDERS.items()]
CLOUD_PROVIDERS = ("grok", "openai", "claude", "gemini")

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODELS: Dict[str, str] = {
    "offline": "",
    "ollama": "qwen3.5:4b",
    "grok": "grok-2-vision-latest",
    "openai": "gpt-4o-mini",
    "claude": "claude-sonnet-4-20250514",
    "gemini": "gemini-2.5-flash",
}

GOALS: Dict[str, str] = {
    "freeform_cad": "Freeform CAD edit (SolidCraft / Fusion 360)",
    "print_3d": "3D Print (high detail)",
    "balanced": "Balanced (general)",
}
GOAL_CHOICES: List[Tuple[str, str]] = [(label, key) for key, label in GOALS.items()]
DEFAULT_GOAL = "freeform_cad"

SUBJECT_TYPES = ("mechanical", "organic", "mixed")

# Exact UI control keys in app/main.py that the assistant can recommend and apply.
APPLY_KEYS: Tuple[str, ...] = (
    "hard_surface",
    "hard_surface_strength",
    "export_quads",
    "quad_faces",
    "quad_align",
    "quad_feature_angle",
    "quad_group_flat",
    "quad_adaptive",
    "simplify",
    "ss_steps",
    "slat_steps",
    "bg_model",
    "cleanup",
    "cleanup_shadows",
    "cleanup_color",
    "multi_image_mode",
)

# Max images and image dimension sent to vision LLMs.
MAX_VISION_IMAGES = 4
MAX_VISION_DIM = 768
DEFAULT_TIMEOUT_S = 60

# Known vision-capable Ollama model name patterns (carefully excludes text-only
# qwen3:8b, qwen3:14b, qwen2.5-coder:14b, etc.).
_VISION_NAME_PATTERNS: Tuple[re.Pattern, ...] = (
    re.compile(r"(?:^|[/:_-])qwen3\.5(?:$|[/:_.-])", re.IGNORECASE),
    re.compile(r"(?:^|[/:_-])qwen2(?:\.5)?-?vl(?:$|[/:_.-])", re.IGNORECASE),
    re.compile(r"(?:^|[/:_-])gemma[34](?:$|[/:_.-])", re.IGNORECASE),
    re.compile(r"llama3\.2-vision", re.IGNORECASE),
    re.compile(r"(?:^|[/:_-])llava", re.IGNORECASE),
    re.compile(r"minicpm-v", re.IGNORECASE),
    re.compile(r"(?:^|[/:_-])pixtral", re.IGNORECASE),
    re.compile(r"internvl", re.IGNORECASE),
    re.compile(r"moondream", re.IGNORECASE),
    re.compile(r"bakllava", re.IGNORECASE),
    re.compile(r"granite3\.2-vision", re.IGNORECASE),
    re.compile(r"mistral-small3\.1", re.IGNORECASE),
    re.compile(r"kimi-vl", re.IGNORECASE),
    re.compile(r"smolvlm", re.IGNORECASE),
)

_LABEL_SUFFIX_RE = re.compile(r"\s+\[(?:vision|text-only)\]\s*$", re.IGNORECASE)


@dataclass
class Recommendation:
    subject_type: str
    summary: str
    tips: List[str]
    settings: Dict[str, Any]
    provider_used: str
    goal: str = DEFAULT_GOAL

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Recommendation":
        return cls(
            subject_type=str(data.get("subject_type", "mixed")),
            summary=str(data.get("summary", "")),
            tips=[str(t) for t in (data.get("tips") or [])],
            settings=dict(data.get("settings") or {}),
            provider_used=str(data.get("provider_used", PROVIDERS["offline"])),
            goal=str(data.get("goal", DEFAULT_GOAL)),
        )


# ---- Config persistence (stored alongside settings in settings.json) ----

def default_config() -> Dict[str, Any]:
    return {
        "provider": "offline",
        "ollama_url": DEFAULT_OLLAMA_URL,
        "models": dict(DEFAULT_MODELS),
        "api_keys": {p: "" for p in CLOUD_PROVIDERS},
    }


def _sanitize_config(raw: Any) -> Dict[str, Any]:
    cfg = default_config()
    if not isinstance(raw, dict):
        return cfg
    provider = raw.get("provider")
    if isinstance(provider, str) and provider in PROVIDERS:
        cfg["provider"] = provider
    ollama_url = raw.get("ollama_url")
    if isinstance(ollama_url, str) and ollama_url.strip():
        cfg["ollama_url"] = ollama_url.strip().rstrip("/")
    models = raw.get("models")
    if isinstance(models, dict):
        for p in PROVIDERS:
            val = models.get(p)
            if isinstance(val, str) and val.strip():
                cfg["models"][p] = strip_model_label(val)
    api_keys = raw.get("api_keys")
    if isinstance(api_keys, dict):
        for p in CLOUD_PROVIDERS:
            val = api_keys.get(p)
            if isinstance(val, str):
                cfg["api_keys"][p] = val.strip()
    return cfg


def load_config() -> Dict[str, Any]:
    """Load saved AI assistant config from QuokkaForm's settings.json."""
    p = settings_store.settings_path()
    if not p.is_file():
        return default_config()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return default_config()
    except (OSError, ValueError):
        return default_config()
    return _sanitize_config(data.get("llm_assist"))


def save_config(config: Dict[str, Any]) -> Optional[str]:
    """Save AI assistant config into QuokkaForm's settings.json atomically.

    Preserves existing generation/export settings in settings.json and never
    logs API keys. Returns the path string on success, or None on I/O error.
    """
    clean = _sanitize_config(config)
    p = settings_store.settings_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        existing: Dict[str, Any] = {}
        if p.is_file():
            try:
                loaded = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    existing = loaded
            except (OSError, ValueError):
                existing = {}
        payload: Dict[str, Any] = {
            "version": existing.get("version", settings_store.VERSION),
            "settings": existing.get("settings", dict(settings_store.DEFAULTS)),
            "llm_assist": clean,
        }
        fd, tmp = tempfile.mkstemp(prefix="settings_", suffix=".tmp", dir=p.parent)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        os.replace(tmp, p)
    except OSError:
        return None
    return str(p)


def strip_model_label(model_text: str) -> str:
    """Remove trailing ' [vision]' / ' [text-only]' tag from a model label."""
    if not isinstance(model_text, str):
        return ""
    return _LABEL_SUFFIX_RE.sub("", model_text).strip()


# ---- Image preparation ----

def _prepare_pil_images(images: Sequence[Any], max_images: int = MAX_VISION_IMAGES) -> List[Image.Image]:
    out: List[Image.Image] = []
    for item in list(images or [])[:max_images]:
        if isinstance(item, Image.Image):
            im = item
        elif isinstance(item, (str, os.PathLike)):
            im = Image.open(item)
        else:
            continue
        if im.mode == "RGBA":
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[3])
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        out.append(im)
    if not out:
        raise ValueError("Upload at least one image before scanning.")
    return out


def encode_image_jpeg_b64(im: Image.Image, max_dim: int = MAX_VISION_DIM, quality: int = 85) -> str:
    """Resize PIL image to fit within max_dim and return base64 JPEG string."""
    work = im.copy()
    work.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    if work.mode != "RGB":
        work = work.convert("RGB")
    buf = io.BytesIO()
    work.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ---- Clamping & JSON parsing ----

def _goal_defaults(goal: str, subject_type: str = "mixed", num_images: int = 1) -> Dict[str, Any]:
    goal = goal if goal in GOALS else DEFAULT_GOAL
    subject_type = subject_type if subject_type in SUBJECT_TYPES else "mixed"

    if goal == "freeform_cad":
        if subject_type == "mechanical":
            s: Dict[str, Any] = {
                "hard_surface": True,
                "hard_surface_strength": 0.7,
                "export_quads": True,
                "quad_faces": 8000,
                "quad_align": True,
                "quad_feature_angle": 30.0,
                "quad_group_flat": True,
                "quad_adaptive": True,
                "simplify": 0.92,
                "ss_steps": 35,
                "slat_steps": 35,
            }
        elif subject_type == "organic":
            s = {
                "hard_surface": False,
                "hard_surface_strength": 0.0,
                "export_quads": True,
                "quad_faces": 15000,
                "quad_align": True,
                "quad_feature_angle": 40.0,
                "quad_group_flat": True,
                "quad_adaptive": True,
                "simplify": 0.92,
                "ss_steps": 35,
                "slat_steps": 35,
            }
        else:
            s = {
                "hard_surface": True,
                "hard_surface_strength": 0.45,
                "export_quads": True,
                "quad_faces": 12000,
                "quad_align": True,
                "quad_feature_angle": 35.0,
                "quad_group_flat": True,
                "quad_adaptive": True,
                "simplify": 0.92,
                "ss_steps": 35,
                "slat_steps": 35,
            }
    elif goal == "print_3d":
        s = {
            "hard_surface": subject_type != "organic",
            "hard_surface_strength": 0.75 if subject_type == "mechanical" else (0.4 if subject_type == "mixed" else 0.0),
            "export_quads": False,
            "quad_faces": 40000,
            "quad_align": False,
            "quad_feature_angle": 30.0,
            "quad_group_flat": True,
            "quad_adaptive": True,
            "simplify": 0.85,
            "ss_steps": 40,
            "slat_steps": 40,
        }
    else:  # balanced
        s = {
            "hard_surface": subject_type == "mechanical",
            "hard_surface_strength": 0.6 if subject_type == "mechanical" else 0.0,
            "export_quads": True,
            "quad_faces": 20000,
            "quad_align": True,
            "quad_feature_angle": 30.0,
            "quad_group_flat": True,
            "quad_adaptive": True,
            "simplify": 0.93,
            "ss_steps": 30,
            "slat_steps": 30,
        }

    s["bg_model"] = DEFAULT_BG_MODEL
    s["cleanup"] = False
    s["cleanup_shadows"] = True
    s["cleanup_color"] = True
    if num_images > 1:
        s["multi_image_mode"] = "multidiffusion" if num_images <= 4 else "stochastic"
    return s


def _to_bool(v: Any, default: bool) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    if isinstance(v, str):
        low = v.strip().lower()
        if low in ("true", "yes", "1", "on"):
            return True
        if low in ("false", "no", "0", "off"):
            return False
    return default


def _to_int(v: Any, lo: int, hi: int, default: int) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        try:
            if isinstance(v, str):
                v = float(v.strip())
            else:
                return default
        except ValueError:
            return default
    if v != v:  # NaN
        return default
    return int(min(hi, max(lo, round(v))))


def _to_float(v: Any, lo: float, hi: float, step: float, default: float) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        try:
            if isinstance(v, str):
                v = float(v.strip())
            else:
                return default
        except ValueError:
            return default
    if v != v:  # NaN
        return default
    clamped = min(hi, max(lo, float(v)))
    if step > 0:
        clamped = round(clamped / step) * step
        clamped = min(hi, max(lo, clamped))
    return round(clamped, 4)


def clamp_settings(
    raw: Dict[str, Any],
    goal: str = DEFAULT_GOAL,
    subject_type: str = "mixed",
    num_images: int = 1,
) -> Dict[str, Any]:
    """Validate and safely clamp a settings dict to real app/main.py ranges."""
    defaults = _goal_defaults(goal, subject_type, num_images)
    src = raw if isinstance(raw, dict) else {}

    out: Dict[str, Any] = {}
    out["hard_surface"] = _to_bool(src.get("hard_surface"), defaults["hard_surface"])
    out["hard_surface_strength"] = _to_float(
        src.get("hard_surface_strength"), 0.0, 1.0, 0.05, defaults["hard_surface_strength"]
    )
    if not out["hard_surface"]:
        out["hard_surface_strength"] = 0.0

    out["export_quads"] = _to_bool(src.get("export_quads"), defaults["export_quads"])
    out["quad_faces"] = _to_int(src.get("quad_faces"), QUAD_MIN, QUAD_MAX, defaults["quad_faces"])
    out["quad_align"] = _to_bool(src.get("quad_align"), defaults["quad_align"])
    if out["quad_faces"] > 30000:
        out["quad_align"] = False
    out["quad_feature_angle"] = _to_float(
        src.get("quad_feature_angle"), 5.0, 90.0, 1.0, defaults["quad_feature_angle"]
    )
    out["quad_group_flat"] = _to_bool(src.get("quad_group_flat"), defaults["quad_group_flat"])
    out["quad_adaptive"] = _to_bool(src.get("quad_adaptive"), defaults["quad_adaptive"])

    out["simplify"] = _to_float(src.get("simplify"), 0.5, 0.98, 0.01, defaults["simplify"])
    out["ss_steps"] = _to_int(src.get("ss_steps"), 1, 50, defaults["ss_steps"])
    out["slat_steps"] = _to_int(src.get("slat_steps"), 1, 50, defaults["slat_steps"])

    bg = src.get("bg_model")
    out["bg_model"] = bg if isinstance(bg, str) and bg in BG_MODELS else defaults["bg_model"]

    out["cleanup"] = _to_bool(src.get("cleanup"), defaults["cleanup"])
    out["cleanup_shadows"] = _to_bool(src.get("cleanup_shadows"), defaults["cleanup_shadows"])
    out["cleanup_color"] = _to_bool(src.get("cleanup_color"), defaults["cleanup_color"])

    if num_images > 1:
        mm = src.get("multi_image_mode")
        out["multi_image_mode"] = (
            mm if isinstance(mm, str) and mm in ("stochastic", "multidiffusion") else defaults["multi_image_mode"]
        )

    return out


def extract_json_object(text: str) -> Dict[str, Any]:
    """Extract the first valid JSON object from raw LLM text (handles fences/prose)."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty response from model.")
    cleaned = text.strip()

    # Try fenced code blocks first
    fence_re = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", flags=re.DOTALL | re.IGNORECASE)
    for m in fence_re.finditer(cleaned):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass

    # Try whole string directly
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass

    # Fallback: scan balanced braces from first '{'
    start = cleaned.find("{")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(cleaned)):
            ch = cleaned[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = cleaned[start : i + 1]
                        try:
                            obj = json.loads(candidate)
                            if isinstance(obj, dict):
                                return obj
                        except ValueError:
                            break
        start = cleaned.find("{", start + 1)

    raise ValueError("Could not find a valid JSON object in the model response.")


def parse_recommendation_json(
    text: str,
    provider_used: str,
    goal: str = DEFAULT_GOAL,
    num_images: int = 1,
) -> Recommendation:
    """Parse LLM JSON text into a safely clamped Recommendation."""
    data = extract_json_object(text)
    subj = str(data.get("subject_type", "mixed")).strip().lower()
    if subj not in SUBJECT_TYPES:
        subj = "mixed"

    summary = str(data.get("summary") or "").strip()
    if not summary:
        summary = f"Detected a {subj} subject and tailored settings for {GOALS.get(goal, GOALS[DEFAULT_GOAL])}."

    raw_tips = data.get("tips")
    tips: List[str] = []
    if isinstance(raw_tips, list):
        for t in raw_tips:
            s = str(t).strip()
            if s:
                tips.append(s)
    elif isinstance(raw_tips, str) and raw_tips.strip():
        tips.append(raw_tips.strip())
    tips = tips[:3]

    raw_settings = data.get("settings") if isinstance(data.get("settings"), dict) else data
    clamped = clamp_settings(raw_settings, goal=goal, subject_type=subj, num_images=num_images)

    return Recommendation(
        subject_type=subj,
        summary=summary,
        tips=tips,
        settings=clamped,
        provider_used=provider_used,
        goal=goal if goal in GOALS else DEFAULT_GOAL,
    )


# ---- Offline built-in analyzer ----

def _analyze_single_image_metrics(im: Image.Image) -> Dict[str, float]:
    work = im.copy()
    work.thumbnail((512, 512), Image.Resampling.BILINEAR)
    arr = np.asarray(work.convert("RGB"), dtype=np.float32) / 255.0
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    # Simple Sobel-like gradients
    gx = np.zeros_like(lum)
    gy = np.zeros_like(lum)
    gx[1:-1, 1:-1] = (
        (lum[0:-2, 2:] + 2.0 * lum[1:-1, 2:] + lum[2:, 2:])
        - (lum[0:-2, 0:-2] + 2.0 * lum[1:-1, 0:-2] + lum[2:, 0:-2])
    ) / 8.0
    gy[1:-1, 1:-1] = (
        (lum[2:, 0:-2] + 2.0 * lum[2:, 1:-1] + lum[2:, 2:])
        - (lum[0:-2, 0:-2] + 2.0 * lum[0:-2, 1:-1] + lum[0:-2, 2:])
    ) / 8.0
    mag = np.hypot(gx, gy)

    p88 = float(np.percentile(mag, 88))
    p99 = float(np.percentile(mag, 99))
    mean_mag = float(np.mean(mag))
    sharpness = p99 / (mean_mag + 1e-4)

    strong = mag > max(p88, 0.04)
    if np.any(strong):
        angles = np.degrees(np.arctan2(gy[strong], gx[strong])) % 90.0
        dist_hv = np.minimum(angles, 90.0 - angles)
        dist_45 = np.abs(angles - 45.0)
        axis_aligned = float(np.mean((dist_hv <= 10.0) | (dist_45 <= 6.0)))
    else:
        axis_aligned = 0.0

    # Flat-panel ratio inside central 60% crop (mechanical parts have crisp edges + flat regions)
    h, w = lum.shape
    cy0, cy1 = int(h * 0.2), int(h * 0.8)
    cx0, cx1 = int(w * 0.2), int(w * 0.8)
    center_mag = mag[cy0:cy1, cx0:cx1]
    flat_ratio = float(np.mean(center_mag < 0.012)) if center_mag.size else 0.0

    # Brightness / contrast / shadows
    mean_lum = float(np.mean(lum))
    std_lum = float(np.std(lum))
    dark_frac = float(np.mean(lum < 0.12))
    bright_frac = float(np.mean(lum > 0.92))

    # Border clutter (10% frame around image)
    bh = max(2, int(h * 0.1))
    bw = max(2, int(w * 0.1))
    border_pixels = np.concatenate(
        [
            arr[:bh, :, :].reshape(-1, 3),
            arr[-bh:, :, :].reshape(-1, 3),
            arr[bh:-bh, :bw, :].reshape(-1, 3),
            arr[bh:-bh, -bw:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    border_std = float(np.mean(np.std(border_pixels, axis=0)))

    return {
        "axis_aligned": axis_aligned,
        "sharpness": sharpness,
        "flat_ratio": flat_ratio,
        "mean_lum": mean_lum,
        "std_lum": std_lum,
        "dark_frac": dark_frac,
        "bright_frac": bright_frac,
        "border_std": border_std,
    }


def analyze_offline(images: Sequence[Any], goal: str = DEFAULT_GOAL) -> Recommendation:
    """Fast local PIL + NumPy image analyzer (no GPU / VRAM required)."""
    goal = goal if goal in GOALS else DEFAULT_GOAL
    pil_images = _prepare_pil_images(images)
    num_images = len(pil_images)

    metrics_list = [_analyze_single_image_metrics(im) for im in pil_images]
    avg = {k: float(np.mean([m[k] for m in metrics_list])) for k in metrics_list[0]}

    # Combine axis-aligned edges, edge sharpness concentration, and flat-panel ratio.
    sharp_norm = min(1.0, max(0.0, (avg["sharpness"] - 4.0) / 14.0))
    mech_score = 0.50 * avg["axis_aligned"] + 0.30 * sharp_norm + 0.20 * avg["flat_ratio"]

    if mech_score >= 0.56:
        subject_type = "mechanical"
    elif mech_score <= 0.38:
        subject_type = "organic"
    else:
        subject_type = "mixed"

    settings = _goal_defaults(goal, subject_type, num_images)

    # Lighting / shadow check -> AI Cleanup (trigger if any view has heavy shadows or poor exposure)
    max_dark = max(m["dark_frac"] for m in metrics_list)
    min_lum = min(m["mean_lum"] for m in metrics_list)
    max_lum = max(m["mean_lum"] for m in metrics_list)
    min_std = min(m["std_lum"] for m in metrics_list)
    needs_shadows = max_dark > 0.22 or min_lum < 0.30
    needs_color = min_lum < 0.32 or max_lum > 0.84 or min_std < 0.14
    if needs_shadows or needs_color:
        settings["cleanup"] = True
        settings["cleanup_shadows"] = needs_shadows
        settings["cleanup_color"] = needs_color

    # Background clutter check -> BiRefNet full vs lite
    cluttered_bg = max(m["border_std"] for m in metrics_list) > 0.16
    if cluttered_bg:
        settings["bg_model"] = "birefnet-general"
    else:
        settings["bg_model"] = "birefnet-general-lite"

    settings = clamp_settings(settings, goal=goal, subject_type=subject_type, num_images=num_images)

    # Build plain-English summary & practical tips
    subj_desc = {
        "mechanical": "crisp edges and flat panels (mechanical / hard-surface)",
        "organic": "smooth, curved contours (organic form)",
        "mixed": "a mix of structured edges and curved surfaces",
    }[subject_type]
    summary = (
        f"Image analysis sees {subj_desc}. "
        f"Settings are tuned for **{GOALS[goal]}**"
        + (f" across {num_images} views." if num_images > 1 else ".")
    )

    tips: List[str] = []
    if goal == "freeform_cad":
        tips.append(
            f"CAD quad OBJ is enabled at {settings['quad_faces']:,} feature-aligned quads so the cage imports cleanly "
            "for freeform editing in SolidCraft or Fusion 360 Form / T-Splines."
        )
    elif goal == "print_3d":
        tips.append(
            "Check Known scale (real-world mm) and enable Flatten base if the bottom needs to sit flush on the build plate."
        )

    if cluttered_bg:
        tips.append(
            "The background looks textured or busy — switched to BiRefNet full and recommend clicking 'Preview cutout' first."
        )
    if settings["cleanup"]:
        tips.append(
            "Enabled AI Cleanup to lift dark shadows and balance lighting before TRELLIS runs."
        )
    if num_images == 1:
        tips.append(
            "For even better back-side accuracy, uploading 4–8 evenly spaced photos of the same object helps TRELLIS."
        )
    else:
        tips.append(
            f"Using {settings.get('multi_image_mode', 'stochastic')} multi-image mode for {num_images} photos."
        )

    return Recommendation(
        subject_type=subject_type,
        summary=summary,
        tips=tips[:3],
        settings=settings,
        provider_used=PROVIDERS["offline"],
        goal=goal,
    )


# ---- Prompt builder for vision LLMs ----

def _build_prompts(goal: str, num_images: int) -> Tuple[str, str]:
    goal = goal if goal in GOALS else DEFAULT_GOAL
    goal_label = GOALS[goal]
    goal_guidance = {
        "freeform_cad": (
            "The user wants a clean, editable freeform quad mesh that can be opened and edited in "
            "SolidCraft or Fusion 360 (Form / T-Splines). Set export_quads=true, quad_align=true, "
            "quad_group_flat=true, quad_adaptive=true, and pick a clean editable quad cage count "
            "(typically 5,000-12,000 for simple/mechanical parts or 10,000-25,000 for detailed/organic forms; "
            "stay <= 30,000 so feature alignment stays active). Include at least one tip about freeform editing "
            "in SolidCraft / Fusion 360."
        ),
        "print_3d": (
            "The user wants high-detail 3D printing output (STL/OBJ). Prioritise surface fidelity "
            "(lower simplify around 0.80-0.88, ss_steps/slat_steps around 35-45). Set export_quads=false unless "
            "quads are helpful."
        ),
        "balanced": (
            "The user wants a balanced general-purpose 3D mesh with good detail and reasonable speed "
            "(simplify around 0.92-0.95, ss_steps/slat_steps around 25-35)."
        ),
    }[goal]

    system_prompt = (
        "You are QuokkaForm's Image-to-3D Settings Assistant. "
        "Inspect the uploaded photo(s) and return ONLY a single valid JSON object (no markdown prose outside JSON) "
        "recommending the best TRELLIS Image-to-3D and CAD export settings.\n\n"
        "Allowed JSON schema:\n"
        "{\n"
        '  "subject_type": "mechanical" | "organic" | "mixed",\n'
        '  "summary": "1-2 plain-English sentences describing what you see and why these settings fit",\n'
        '  "tips": ["1 to 3 concise actionable tips"],\n'
        '  "settings": {\n'
        '    "hard_surface": bool (true for mechanical/hard-edge parts, false for organic),\n'
        '    "hard_surface_strength": float 0.0..1.0 (0.6-0.9 mechanical, 0.35-0.55 mixed, 0.0 organic),\n'
        '    "export_quads": bool,\n'
        '    "quad_faces": int 200..100000 (<=30000 keeps feature alignment active),\n'
        '    "quad_align": bool,\n'
        '    "quad_feature_angle": float 5..90 (degrees, typically 25-40),\n'
        '    "quad_group_flat": bool,\n'
        '    "quad_adaptive": bool,\n'
        '    "simplify": float 0.50..0.98 (lower keeps more mesh detail),\n'
        '    "ss_steps": int 1..50 (Stage 1 sampling steps, typically 25-45),\n'
        '    "slat_steps": int 1..50 (Stage 2 sampling steps, typically 25-45),\n'
        '    "bg_model": "birefnet-general-lite" | "birefnet-general" | "isnet-general-use" | "u2net",\n'
        '    "cleanup": bool (true if dark shadows, low contrast, or poor white balance),\n'
        '    "cleanup_shadows": bool,\n'
        '    "cleanup_color": bool,\n'
        '    "multi_image_mode": "stochastic" | "multidiffusion" (only needed when >1 image)\n'
        "  }\n"
        "}"
    )

    user_prompt = (
        f"Target workflow: {goal_label}.\n"
        f"{goal_guidance}\n"
        f"Number of input photos: {num_images}.\n"
        "Inspect the subject geometry, lighting/shadows, and background clutter, then return the JSON object."
    )
    return system_prompt, user_prompt


# ---- HTTP helper ----

def _http_json(
    url: str,
    method: str = "GET",
    payload: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: int = DEFAULT_TIMEOUT_S,
) -> Dict[str, Any]:
    req_headers = {"Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            body = e.read().decode("utf-8", errors="replace")
            parsed = json.loads(body)
            if isinstance(parsed, dict):
                err = parsed.get("error")
                if isinstance(err, dict):
                    detail = str(err.get("message") or err.get("type") or "")
                elif isinstance(err, str):
                    detail = err
                elif "message" in parsed:
                    detail = str(parsed["message"])
        except Exception:
            detail = ""
        msg = f"HTTP {e.code}" + (f": {detail}" if detail else "")
        raise RuntimeError(msg) from None
    except urllib.error.URLError as e:
        raise RuntimeError(f"Connection failed: {e.reason}") from None


# ---- Ollama helpers ----

def is_ollama_vision_model(name: str, show_info: Optional[Dict[str, Any]] = None) -> bool:
    """Detect whether an Ollama model supports vision inputs."""
    clean_name = strip_model_label(name)
    if isinstance(show_info, dict):
        caps = show_info.get("capabilities")
        if isinstance(caps, list) and any(str(c).lower() == "vision" for c in caps):
            return True
        model_info = show_info.get("model_info")
        if isinstance(model_info, dict):
            for k in model_info:
                kl = str(k).lower()
                if "vision" in kl or "mmproj" in kl or "projector" in kl:
                    return True
        details = show_info.get("details")
        if isinstance(details, dict):
            fams = details.get("families") or []
            if isinstance(fams, list):
                for f in fams:
                    fl = str(f).lower()
                    if fl in ("clip", "mllama", "qwen25vl", "qwen2vl", "qwen35", "gemma3", "gemma4"):
                        return True
    return any(pat.search(clean_name) for pat in _VISION_NAME_PATTERNS)


def list_ollama_models(base_url: str = DEFAULT_OLLAMA_URL, timeout: int = 8) -> List[Dict[str, Any]]:
    """Query local Ollama /api/tags + /api/show and classify vision vs text-only models."""
    base = (base_url or DEFAULT_OLLAMA_URL).strip().rstrip("/")
    tags = _http_json(f"{base}/api/tags", method="GET", timeout=timeout)
    raw_models = tags.get("models") if isinstance(tags, dict) else []
    results: List[Dict[str, Any]] = []
    for entry in raw_models or []:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or entry.get("model") or "").strip()
        if not name:
            continue
        show_info: Optional[Dict[str, Any]] = None
        try:
            show_info = _http_json(
                f"{base}/api/show",
                method="POST",
                payload={"name": name},
                timeout=min(timeout, 5),
            )
        except RuntimeError:
            show_info = None
        vision = is_ollama_vision_model(name, show_info)
        label = f"{name} [vision]" if vision else f"{name} [text-only]"
        results.append({"name": name, "vision": vision, "label": label})

    # Vision models first, then alphabetical
    results.sort(key=lambda m: (not m["vision"], m["name"].lower()))
    return results


def analyze_with_ollama(
    images: Sequence[Any],
    model: str,
    base_url: str = DEFAULT_OLLAMA_URL,
    goal: str = DEFAULT_GOAL,
    timeout: int = DEFAULT_TIMEOUT_S,
) -> Recommendation:
    """Analyze image(s) with Local Ollama, always sending keep_alive=0 to free VRAM."""
    pil_images = _prepare_pil_images(images)
    clean_model = strip_model_label(model) or DEFAULT_MODELS["ollama"]
    base = (base_url or DEFAULT_OLLAMA_URL).strip().rstrip("/")
    b64_images = [encode_image_jpeg_b64(im) for im in pil_images]
    system_prompt, user_prompt = _build_prompts(goal, len(pil_images))

    payload = {
        "model": clean_model,
        "stream": False,
        "keep_alive": 0,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt, "images": b64_images},
        ],
    }
    resp = _http_json(f"{base}/api/chat", method="POST", payload=payload, timeout=timeout)
    content = ""
    if isinstance(resp, dict):
        msg = resp.get("message")
        if isinstance(msg, dict):
            content = str(msg.get("content") or "")
    return parse_recommendation_json(
        content,
        provider_used=f"{PROVIDERS['ollama']} ({clean_model})",
        goal=goal,
        num_images=len(pil_images),
    )


# ---- Cloud vision providers ----

def _analyze_openai_compatible(
    url: str,
    provider_key: str,
    api_key: str,
    model: str,
    images: Sequence[Any],
    goal: str = DEFAULT_GOAL,
    timeout: int = DEFAULT_TIMEOUT_S,
) -> Recommendation:
    key = (api_key or "").strip()
    if not key:
        raise ValueError(f"Enter your {PROVIDERS[provider_key]} API key in the Setup tab first.")
    pil_images = _prepare_pil_images(images)
    clean_model = strip_model_label(model) or DEFAULT_MODELS[provider_key]
    system_prompt, user_prompt = _build_prompts(goal, len(pil_images))

    content_blocks: List[Dict[str, Any]] = [{"type": "text", "text": user_prompt}]
    for im in pil_images:
        b64 = encode_image_jpeg_b64(im)
        content_blocks.append(
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
        )

    payload = {
        "model": clean_model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content_blocks},
        ],
    }
    resp = _http_json(
        url,
        method="POST",
        payload=payload,
        headers={"Authorization": f"Bearer {key}"},
        timeout=timeout,
    )
    choices = resp.get("choices") if isinstance(resp, dict) else None
    text = ""
    if isinstance(choices, list) and choices:
        msg = choices[0].get("message") if isinstance(choices[0], dict) else None
        if isinstance(msg, dict):
            text = str(msg.get("content") or "")
    return parse_recommendation_json(
        text,
        provider_used=f"{PROVIDERS[provider_key]} ({clean_model})",
        goal=goal,
        num_images=len(pil_images),
    )


def analyze_with_grok(
    images: Sequence[Any],
    api_key: str,
    model: str = DEFAULT_MODELS["grok"],
    goal: str = DEFAULT_GOAL,
    timeout: int = DEFAULT_TIMEOUT_S,
) -> Recommendation:
    return _analyze_openai_compatible(
        "https://api.x.ai/v1/chat/completions",
        "grok",
        api_key,
        model,
        images,
        goal=goal,
        timeout=timeout,
    )


def analyze_with_openai(
    images: Sequence[Any],
    api_key: str,
    model: str = DEFAULT_MODELS["openai"],
    goal: str = DEFAULT_GOAL,
    timeout: int = DEFAULT_TIMEOUT_S,
) -> Recommendation:
    return _analyze_openai_compatible(
        "https://api.openai.com/v1/chat/completions",
        "openai",
        api_key,
        model,
        images,
        goal=goal,
        timeout=timeout,
    )


def analyze_with_claude(
    images: Sequence[Any],
    api_key: str,
    model: str = DEFAULT_MODELS["claude"],
    goal: str = DEFAULT_GOAL,
    timeout: int = DEFAULT_TIMEOUT_S,
) -> Recommendation:
    key = (api_key or "").strip()
    if not key:
        raise ValueError("Enter your Claude (Anthropic) API key in the Setup tab first.")
    pil_images = _prepare_pil_images(images)
    clean_model = strip_model_label(model) or DEFAULT_MODELS["claude"]
    system_prompt, user_prompt = _build_prompts(goal, len(pil_images))

    blocks: List[Dict[str, Any]] = []
    for im in pil_images:
        blocks.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": encode_image_jpeg_b64(im),
                },
            }
        )
    blocks.append({"type": "text", "text": user_prompt})

    payload = {
        "model": clean_model,
        "max_tokens": 1024,
        "system": system_prompt,
        "messages": [{"role": "user", "content": blocks}],
    }
    resp = _http_json(
        "https://api.anthropic.com/v1/messages",
        method="POST",
        payload=payload,
        headers={
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
        },
        timeout=timeout,
    )
    text_parts: List[str] = []
    for block in (resp.get("content") or []) if isinstance(resp, dict) else []:
        if isinstance(block, dict) and block.get("type") == "text":
            text_parts.append(str(block.get("text") or ""))
    return parse_recommendation_json(
        "\n".join(text_parts),
        provider_used=f"{PROVIDERS['claude']} ({clean_model})",
        goal=goal,
        num_images=len(pil_images),
    )


def analyze_with_gemini(
    images: Sequence[Any],
    api_key: str,
    model: str = DEFAULT_MODELS["gemini"],
    goal: str = DEFAULT_GOAL,
    timeout: int = DEFAULT_TIMEOUT_S,
) -> Recommendation:
    key = (api_key or "").strip()
    if not key:
        raise ValueError("Enter your Gemini (Google) API key in the Setup tab first.")
    pil_images = _prepare_pil_images(images)
    clean_model = strip_model_label(model) or DEFAULT_MODELS["gemini"]
    system_prompt, user_prompt = _build_prompts(goal, len(pil_images))

    parts: List[Dict[str, Any]] = [{"text": user_prompt}]
    for im in pil_images:
        parts.append(
            {
                "inline_data": {
                    "mime_type": "image/jpeg",
                    "data": encode_image_jpeg_b64(im),
                }
            }
        )

    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"temperature": 0.2},
    }
    safe_model = urllib.parse.quote(clean_model, safe="")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{safe_model}:generateContent"
    resp = _http_json(
        url,
        method="POST",
        payload=payload,
        headers={"x-goog-api-key": key},
        timeout=timeout,
    )
    text_parts: List[str] = []
    candidates = resp.get("candidates") if isinstance(resp, dict) else []
    if isinstance(candidates, list) and candidates:
        content = candidates[0].get("content") if isinstance(candidates[0], dict) else {}
        for part in (content.get("parts") or []) if isinstance(content, dict) else []:
            if isinstance(part, dict) and "text" in part:
                text_parts.append(str(part["text"]))
    return parse_recommendation_json(
        "\n".join(text_parts),
        provider_used=f"{PROVIDERS['gemini']} ({clean_model})",
        goal=goal,
        num_images=len(pil_images),
    )


# ---- Unified entrypoints ----

def analyze_images(
    images: Sequence[Any],
    config: Optional[Dict[str, Any]] = None,
    goal: str = DEFAULT_GOAL,
    timeout: int = DEFAULT_TIMEOUT_S,
) -> Recommendation:
    """Dispatch image analysis to the configured provider."""
    cfg = _sanitize_config(config if config is not None else load_config())
    provider = cfg["provider"]
    model = cfg["models"].get(provider, DEFAULT_MODELS.get(provider, ""))

    if provider == "offline":
        return analyze_offline(images, goal=goal)
    if provider == "ollama":
        return analyze_with_ollama(
            images,
            model=model,
            base_url=cfg["ollama_url"],
            goal=goal,
            timeout=timeout,
        )
    api_key = cfg["api_keys"].get(provider, "")
    if provider == "grok":
        return analyze_with_grok(images, api_key=api_key, model=model, goal=goal, timeout=timeout)
    if provider == "openai":
        return analyze_with_openai(images, api_key=api_key, model=model, goal=goal, timeout=timeout)
    if provider == "claude":
        return analyze_with_claude(images, api_key=api_key, model=model, goal=goal, timeout=timeout)
    if provider == "gemini":
        return analyze_with_gemini(images, api_key=api_key, model=model, goal=goal, timeout=timeout)
    return analyze_offline(images, goal=goal)


def test_connection(config: Optional[Dict[str, Any]] = None, timeout: int = 10) -> Tuple[bool, str]:
    """Verify connectivity for the configured provider without leaking API keys."""
    cfg = _sanitize_config(config if config is not None else load_config())
    provider = cfg["provider"]

    if provider == "offline":
        return True, "Offline (built-in) analyzer is ready — no external service, API key, or extra VRAM needed."

    if provider == "ollama":
        base = cfg["ollama_url"]
        chosen = strip_model_label(cfg["models"].get("ollama", ""))
        try:
            models = list_ollama_models(base, timeout=timeout)
        except RuntimeError as e:
            return False, f"Could not reach Ollama at `{base}` ({e}). Make sure Ollama is running."
        if not models:
            return False, f"Connected to Ollama at `{base}`, but no models are installed yet."
        vision_models = [m["name"] for m in models if m["vision"]]
        by_name = {m["name"]: m for m in models}
        if chosen and chosen in by_name:
            if by_name[chosen]["vision"]:
                return (
                    True,
                    f"Connected to Ollama at `{base}`. Selected model `{chosen}` supports vision "
                    f"({len(vision_models)} vision model(s) of {len(models)} installed).",
                )
            hint = f" Try: {', '.join(vision_models[:3])}." if vision_models else " Pull a vision model such as `qwen3.5:4b`."
            return (
                False,
                f"Connected to Ollama, but `{chosen}` is text-only and cannot scan photos.{hint}",
            )
        if vision_models:
            return (
                True,
                f"Connected to Ollama at `{base}` ({len(models)} installed; vision models: {', '.join(vision_models[:4])}).",
            )
        return (
            False,
            f"Connected to Ollama at `{base}` ({len(models)} model(s)), but none are vision-capable. "
            "Pull a vision model like `qwen3.5:4b`.",
        )

    api_key = cfg["api_keys"].get(provider, "")
    if not api_key:
        return False, f"No API key entered for {PROVIDERS[provider]}."

    try:
        if provider == "grok":
            _http_json(
                "https://api.x.ai/v1/models",
                method="GET",
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=timeout,
            )
        elif provider == "openai":
            _http_json(
                "https://api.openai.com/v1/models",
                method="GET",
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=timeout,
            )
        elif provider == "claude":
            _http_json(
                "https://api.anthropic.com/v1/models",
                method="GET",
                headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
                timeout=timeout,
            )
        elif provider == "gemini":
            _http_json(
                "https://generativelanguage.googleapis.com/v1beta/models",
                method="GET",
                headers={"x-goog-api-key": api_key},
                timeout=timeout,
            )
    except RuntimeError as e:
        return False, f"{PROVIDERS[provider]} connection failed ({e}). Check your API key and internet connection."

    chosen_model = cfg["models"].get(provider, DEFAULT_MODELS[provider])
    return True, f"Connected to {PROVIDERS[provider]} (model: `{chosen_model}`)."


# ---- Display formatting ----

def format_recommendation_md(rec: Recommendation, applied: bool = False) -> str:
    """Format a Recommendation as clean Markdown (never includes secrets)."""
    s = rec.settings
    goal_label = GOALS.get(rec.goal, GOALS[DEFAULT_GOAL])
    lines = [
        f"**Detected:** {rec.subject_type.capitalize()} &nbsp;|&nbsp; **Workflow:** {goal_label} "
        f"&nbsp;|&nbsp; **Via:** {rec.provider_used}",
        "",
        rec.summary,
        "",
        "**Recommended settings:**",
        f"- **Hard-surface:** {'On' if s.get('hard_surface') else 'Off'}"
        + (f" (strength {s.get('hard_surface_strength', 0):.2f})" if s.get("hard_surface") else ""),
        f"- **CAD Quad OBJ:** {'On' if s.get('export_quads') else 'Off'}"
        + (
            f" — {int(s.get('quad_faces', 20000)):,} quads, "
            f"{'feature-aligned' if s.get('quad_align') else 'even'} "
            f"(angle {s.get('quad_feature_angle', 30):.0f}°)"
            if s.get("export_quads")
            else ""
        ),
        f"- **Sampling / detail:** Stage 1 {s.get('ss_steps', 25)} steps, Stage 2 {s.get('slat_steps', 25)} steps, "
        f"simplify {s.get('simplify', 0.95):.2f}",
        f"- **Background & cleanup:** `{s.get('bg_model', DEFAULT_BG_MODEL)}`, "
        f"AI Cleanup {'On' if s.get('cleanup') else 'Off'}",
    ]
    if "multi_image_mode" in s:
        lines.append(f"- **Multi-image mode:** `{s['multi_image_mode']}`")
    if rec.tips:
        lines.append("")
        lines.append("**Tips:**")
        for tip in rec.tips:
            lines.append(f"- {tip}")
    if applied:
        lines.append("")
        lines.append("✅ **Applied recommended settings to the controls below.**")
    return "\n".join(lines)
