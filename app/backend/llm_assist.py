"""
AI Settings Assistant (LLM) for QuokkaForm.

Strictly advisory, schema-clamped settings assistant that scans uploaded
photo(s) and recommends Image-to-3D settings with a plain-English explanation,
deep-pocket/thin-feature risk warning, and practical tips.

Supports five providers with zero extra pip dependencies (stdlib + PIL + NumPy):
- offline: Built-in local image analysis (0 extra VRAM, works out of the box)
- ollama:  Local Ollama vision model (deterministic keep_alive=0 + /api/ps unload)
- openai:  OpenAI ChatGPT API
- claude:  Anthropic Claude Messages API
- gemini:  Google Gemini generateContent API

Security & VRAM hygiene:
- On Windows, API keys are stored in Windows Credential Manager via stdlib
  ctypes (advapi32.dll CredWriteW / CredReadW / CredDeleteW) and never written
  in plaintext to settings.json.
- On non-Windows (or if Credential Manager is unavailable), plaintext JSON
  storage requires explicit opt-in (allow_plaintext_key_fallback=True).
- redact_secrets() strips raw API keys and tokens from logs, errors, settings
  dumps, and History snapshots.
"""

from __future__ import annotations

import base64
import ctypes
import gc
import io
import json
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from . import runtime, settings_store
from .background import BG_MODELS, DEFAULT_BG_MODEL
from .cad_quads import FEATURE_MAX_QUADS, QUAD_MAX, QUAD_MIN
from .texturing import DEFAULT_TEXTURE_MODE, TEXTURE_MODES

# ---- Providers & workflow goals ----

PROVIDERS: Dict[str, str] = {
    "offline": "Offline (built-in)",
    "ollama": "Local Ollama",
    "openai": "ChatGPT (OpenAI)",
    "claude": "Claude (Anthropic)",
    "gemini": "Gemini (Google)",
}
PROVIDER_CHOICES: List[Tuple[str, str]] = [(label, key) for key, label in PROVIDERS.items()]
CLOUD_PROVIDERS = ("openai", "claude", "gemini")

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODELS: Dict[str, str] = {
    "offline": "",
    "ollama": "qwen3.5:9b",
    "openai": "gpt-4o-mini",
    "claude": "claude-sonnet-4-20250514",
    "gemini": "gemini-2.5-flash",
}

GOALS: Dict[str, str] = {
    "freeform_cad": "Freeform CAD edit (Fusion 360; SolidCraft best-effort)",
    "print_3d": "3D Print (high detail)",
    "balanced": "Balanced (general)",
}
GOAL_CHOICES: List[Tuple[str, str]] = [(label, key) for key, label in GOALS.items()]
DEFAULT_GOAL = "freeform_cad"

SUBJECT_TYPES = ("mechanical", "organic", "mixed")
DEEP_POCKET_LEVELS = ("none", "moderate", "high")

# Strict allowlist of real UI control keys in app/main.py that the assistant may
# recommend and apply. LLM output can NEVER trigger re-exports, batch overrides,
# or arbitrary file paths.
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
    "texture_mode",
    "multi_image_mode",
)
ALLOWED_SETTING_KEYS = frozenset(APPLY_KEYS)

# Accepted aliases from LLM JSON -> canonical app/main.py control key.
_SETTING_ALIASES: Dict[str, str] = {
    "quad_target": "quad_faces",
    "target_quads": "quad_faces",
    "feature_align": "quad_align",
    "align_quads": "quad_align",
    "cad_align": "quad_align",
    "texture_bake": "texture_mode",
    "stage1_steps": "ss_steps",
    "stage2_steps": "slat_steps",
    "multi_mode": "multi_image_mode",
}

MAX_VISION_IMAGES = 4
MAX_VISION_DIM = 768
DEFAULT_TIMEOUT_S = 60
LOW_VRAM_GUARD_GB = 12.5

DEEP_POCKET_GUIDANCE_BASE = (
    "High risk of bridged vane channels or thin-feature loss in TRELLIS: "
    "(1) inspect the 518x518 cutout preview before generating, "
    "(2) keep the untouched GLB as reference"
)
DEEP_POCKET_MESHSOLID_ROUTING = (
    ", and (3) route impellers, brackets, and gears to MeshSolid "
    "(impeller_param_fit.py, impeller_blade_sweep.py) rather than chasing quads from a photo."
)
# Full guidance (kept for backwards compatibility; includes the MeshSolid routing line).
DEEP_POCKET_GUIDANCE = DEEP_POCKET_GUIDANCE_BASE + DEEP_POCKET_MESHSOLID_ROUTING

# Mechanical pocketed parts for which MeshSolid routing is relevant.
_MECHANICAL_POCKET_WORDS = ("impeller", "turbine", "vane", "gear", "bracket", "slot", "housing")


def deep_pocket_guidance(risk: str, reason: str = "", subject_type: str = "", summary: str = "") -> str:
    """Warning guidance text. The MeshSolid impeller/bracket/gear routing line is only included
    when the risk is HIGH or the reason/subject names a mechanical pocketed part."""
    text = f"{reason} {summary}".lower()
    mechanical = any(wd in text for wd in _MECHANICAL_POCKET_WORDS)
    if risk == "high" or mechanical:
        return DEEP_POCKET_GUIDANCE_BASE + DEEP_POCKET_MESHSOLID_ROUTING
    return DEEP_POCKET_GUIDANCE_BASE + "."

# Known vision-capable Ollama model name patterns (excludes text-only qwen3:8b,
# qwen3:14b, qwen2.5-coder:14b, etc.).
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

# Session-only in-memory API keys (used when Credential Manager is unavailable
# and allow_plaintext_key_fallback is False).
_SESSION_API_KEYS: Dict[str, str] = {}

# Tracks the last Ollama scan so prepare_vram_for_trellis() can enforce a
# deterministic unload before TRELLIS allocates GPU memory.
_LAST_OLLAMA_SESSION: Dict[str, Any] = {"used": False, "base_url": DEFAULT_OLLAMA_URL, "model": "", "unloaded": None}


@dataclass
class Recommendation:
    subject_type: str
    summary: str
    tips: List[str]
    settings: Dict[str, Any]
    provider_used: str
    goal: str = DEFAULT_GOAL
    source: str = "offline_rules"
    provider: str = "offline"
    model: str = ""
    vram_unloaded: Optional[bool] = None
    deep_pocket_risk: str = "none"
    deep_pocket_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def metadata(self) -> Dict[str, Any]:
        """Structured provenance dict for run metadata and History snapshots."""
        out: Dict[str, Any] = {
            "source": self.source,
            "provider": self.provider,
            "model": self.model,
            "vram_unloaded": self.vram_unloaded,
            "goal": self.goal,
            "subject_type": self.subject_type,
            "deep_pocket_risk": self.deep_pocket_risk,
            "deep_pocket_reason": self.deep_pocket_reason,
        }
        if self.deep_pocket_risk in ("moderate", "high"):
            out["deep_pocket_warning"] = deep_pocket_guidance(
                self.deep_pocket_risk, self.deep_pocket_reason, self.subject_type, self.summary
            )
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Recommendation":
        return cls(
            subject_type=str(data.get("subject_type", "mixed")),
            summary=str(data.get("summary", "")),
            tips=[str(t) for t in (data.get("tips") or [])],
            settings=dict(data.get("settings") or {}),
            provider_used=str(data.get("provider_used", PROVIDERS["offline"])),
            goal=str(data.get("goal", DEFAULT_GOAL)),
            source=str(data.get("source", "offline_rules")),
            provider=str(data.get("provider", "offline")),
            model=str(data.get("model", "")),
            vram_unloaded=data.get("vram_unloaded"),
            deep_pocket_risk=str(data.get("deep_pocket_risk", "none")),
            deep_pocket_reason=str(data.get("deep_pocket_reason", "")),
        )


# ---- Secret redaction ----

_SECRET_PATTERNS: Tuple[re.Pattern, ...] = (
    re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bxai-[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bAIza[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._-]{8,}\b", re.IGNORECASE),
)
_SECRET_DICT_KEYS = frozenset(
    {"api_key", "api_keys", "apikey", "token", "access_token", "secret", "password", "authorization", "x-api-key", "x-goog-api-key"}
)


def _known_secret_values(extra: Iterable[str] = ()) -> List[str]:
    vals = set()
    for v in _SESSION_API_KEYS.values():
        if isinstance(v, str) and len(v.strip()) >= 6:
            vals.add(v.strip())
    for v in extra or ():
        if isinstance(v, str) and len(v.strip()) >= 6:
            vals.add(v.strip())
    # Also check settings.json plaintext keys if present (without recursing)
    try:
        p = settings_store.settings_path()
        if p.is_file():
            raw = json.loads(p.read_text(encoding="utf-8"))
            llm = raw.get("llm_assist") if isinstance(raw, dict) else None
            keys = llm.get("api_keys") if isinstance(llm, dict) else None
            if isinstance(keys, dict):
                for v in keys.values():
                    if isinstance(v, str) and len(v.strip()) >= 6:
                        vals.add(v.strip())
    except Exception:
        pass
    return sorted(vals, key=len, reverse=True)


def redact_secrets(obj: Any, extra_secrets: Iterable[str] = ()) -> Any:
    """Recursively redact API keys and tokens from strings, dicts, and lists."""
    known = _known_secret_values(extra_secrets)

    def _clean_str(s: str) -> str:
        out = s
        for secret in known:
            if secret in out:
                out = out.replace(secret, "[REDACTED]")
        for pat in _SECRET_PATTERNS:
            out = pat.sub("[REDACTED]", out)
        return out

    def _walk(x: Any) -> Any:
        if isinstance(x, str):
            return _clean_str(x)
        if isinstance(x, dict):
            res = {}
            for k, v in x.items():
                kl = str(k).strip().lower()
                if kl in _SECRET_DICT_KEYS:
                    if isinstance(v, dict):
                        res[k] = {sub_k: ("[REDACTED]" if sub_v else "") for sub_k, sub_v in v.items()}
                    else:
                        res[k] = "[REDACTED]" if v else ""
                else:
                    res[k] = _walk(v)
            return res
        if isinstance(x, list):
            return [_walk(i) for i in x]
        if isinstance(x, tuple):
            return tuple(_walk(i) for i in x)
        return x

    return _walk(obj)


# ---- Windows Credential Manager (stdlib ctypes advapi32.dll) ----

_CRED_TYPE_GENERIC = 1
_CRED_PERSIST_LOCAL_MACHINE = 2
_CRED_PREFIX = "QuokkaForm/llm_assist/"


def _cred_target(provider: str) -> str:
    return f"{_CRED_PREFIX}{provider}"


def _win_advapi32():
    """Return ctypes.windll.advapi32 on Windows, else None (mockable in tests)."""
    if not sys.platform.startswith("win"):
        return None
    try:
        return ctypes.windll.advapi32
    except Exception:
        return None


class _WinCredBackend:
    """Windows Credential Manager backend via stdlib ctypes (zero pip deps)."""

    def available(self) -> bool:
        return _win_advapi32() is not None

    def write(self, target: str, secret: str) -> bool:
        adv = _win_advapi32()
        if adv is None:
            return False
        try:
            blob = secret.encode("utf-16-le")
            buf = ctypes.create_string_buffer(blob, len(blob))

            class _CREDENTIALW(ctypes.Structure):
                _fields_ = [
                    ("Flags", ctypes.c_uint32),
                    ("Type", ctypes.c_uint32),
                    ("TargetName", ctypes.c_wchar_p),
                    ("Comment", ctypes.c_wchar_p),
                    ("LastWritten", ctypes.c_uint64),
                    ("CredentialBlobSize", ctypes.c_uint32),
                    ("CredentialBlob", ctypes.c_void_p),
                    ("Persist", ctypes.c_uint32),
                    ("AttributeCount", ctypes.c_uint32),
                    ("Attributes", ctypes.c_void_p),
                    ("TargetAlias", ctypes.c_wchar_p),
                    ("UserName", ctypes.c_wchar_p),
                ]

            cred = _CREDENTIALW(
                Flags=0,
                Type=_CRED_TYPE_GENERIC,
                TargetName=target,
                Comment="QuokkaForm AI Settings Assistant API key",
                LastWritten=0,
                CredentialBlobSize=len(blob),
                CredentialBlob=ctypes.cast(buf, ctypes.c_void_p),
                Persist=_CRED_PERSIST_LOCAL_MACHINE,
                AttributeCount=0,
                Attributes=None,
                TargetAlias=None,
                UserName="QuokkaForm",
            )
            return bool(adv.CredWriteW(ctypes.byref(cred), 0))
        except Exception:
            return False

    def read(self, target: str) -> Optional[str]:
        adv = _win_advapi32()
        if adv is None:
            return None
        try:
            class _CREDENTIALW(ctypes.Structure):
                _fields_ = [
                    ("Flags", ctypes.c_uint32),
                    ("Type", ctypes.c_uint32),
                    ("TargetName", ctypes.c_wchar_p),
                    ("Comment", ctypes.c_wchar_p),
                    ("LastWritten", ctypes.c_uint64),
                    ("CredentialBlobSize", ctypes.c_uint32),
                    ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)),
                    ("Persist", ctypes.c_uint32),
                    ("AttributeCount", ctypes.c_uint32),
                    ("Attributes", ctypes.c_void_p),
                    ("TargetAlias", ctypes.c_wchar_p),
                    ("UserName", ctypes.c_wchar_p),
                ]

            pcred = ctypes.POINTER(_CREDENTIALW)()
            if not adv.CredReadW(ctypes.c_wchar_p(target), _CRED_TYPE_GENERIC, 0, ctypes.byref(pcred)):
                return None
            try:
                size = int(pcred.contents.CredentialBlobSize)
                if size <= 0 or not pcred.contents.CredentialBlob:
                    return ""
                raw = bytes(pcred.contents.CredentialBlob[:size])
                return raw.decode("utf-16-le", errors="ignore")
            finally:
                adv.CredFree(pcred)
        except Exception:
            return None

    def delete(self, target: str) -> bool:
        adv = _win_advapi32()
        if adv is None:
            return False
        try:
            return bool(adv.CredDeleteW(ctypes.c_wchar_p(target), _CRED_TYPE_GENERIC, 0))
        except Exception:
            return False


_CRED_BACKEND = _WinCredBackend()


def cred_available() -> bool:
    return _CRED_BACKEND.available()


def cred_write(provider: str, secret: str) -> bool:
    if not secret:
        return cred_delete(provider)
    return _CRED_BACKEND.write(_cred_target(provider), secret)


def cred_read(provider: str) -> Optional[str]:
    return _CRED_BACKEND.read(_cred_target(provider))


def cred_delete(provider: str) -> bool:
    return _CRED_BACKEND.delete(_cred_target(provider))


# ---- Config persistence ----

def default_config() -> Dict[str, Any]:
    return {
        "provider": "offline",
        "ollama_url": DEFAULT_OLLAMA_URL,
        "models": dict(DEFAULT_MODELS),
        "api_keys": {p: "" for p in CLOUD_PROVIDERS},
        "allow_plaintext_key_fallback": False,
        "key_storage": "windows_credential_manager" if cred_available() else "session_only",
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
    if isinstance(raw.get("allow_plaintext_key_fallback"), bool):
        cfg["allow_plaintext_key_fallback"] = raw["allow_plaintext_key_fallback"]
    api_keys = raw.get("api_keys")
    if isinstance(api_keys, dict):
        for p in CLOUD_PROVIDERS:
            val = api_keys.get(p)
            if isinstance(val, str):
                cfg["api_keys"][p] = val.strip()
    return cfg


def load_config() -> Dict[str, Any]:
    """Load saved AI assistant config (merging Windows Credential Manager + session keys)."""
    p = settings_store.settings_path()
    cfg = default_config()
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                cfg = _sanitize_config(data.get("llm_assist"))
        except (OSError, ValueError):
            cfg = default_config()

    # Load keys from Windows Credential Manager when available, else session cache / opt-in JSON
    if cred_available():
        cfg["key_storage"] = "windows_credential_manager"
        for prov in CLOUD_PROVIDERS:
            val = cred_read(prov)
            if val is not None:
                cfg["api_keys"][prov] = val.strip()
    else:
        cfg["key_storage"] = "plaintext_json" if cfg["allow_plaintext_key_fallback"] else "session_only"
        for prov in CLOUD_PROVIDERS:
            if _SESSION_API_KEYS.get(prov):
                cfg["api_keys"][prov] = _SESSION_API_KEYS[prov]
    return cfg


def save_config(config: Dict[str, Any]) -> Tuple[Optional[str], str]:
    """Save AI assistant config atomically.

    - On Windows (Credential Manager available): API keys go to Credential Manager
      and are NEVER written in plaintext to settings.json.
    - Otherwise: API keys are written to settings.json ONLY when
      allow_plaintext_key_fallback=True; if False, keys stay in memory for the
      current session only.

    Returns (path_or_None, storage_note).
    """
    clean = _sanitize_config(config)
    keys_to_store = dict(clean["api_keys"])

    # Update session cache so current session always works
    for prov in CLOUD_PROVIDERS:
        if keys_to_store.get(prov):
            _SESSION_API_KEYS[prov] = keys_to_store[prov]
        else:
            _SESSION_API_KEYS.pop(prov, None)

    json_block = {
        "provider": clean["provider"],
        "ollama_url": clean["ollama_url"],
        "models": dict(clean["models"]),
        "allow_plaintext_key_fallback": bool(clean["allow_plaintext_key_fallback"]),
    }

    has_any_key = any(bool(v) for v in keys_to_store.values())
    storage_note = ""
    if cred_available():
        ok_all = True
        for prov in CLOUD_PROVIDERS:
            if keys_to_store.get(prov):
                ok_all = cred_write(prov, keys_to_store[prov]) and ok_all
            else:
                cred_delete(prov)
        if ok_all:
            json_block["key_storage"] = "windows_credential_manager"
            storage_note = "API keys stored in Windows Credential Manager."
        elif clean["allow_plaintext_key_fallback"]:
            json_block["api_keys"] = keys_to_store
            json_block["key_storage"] = "plaintext_json"
            storage_note = "Credential Manager unavailable; saved keys to settings.json (opt-in plaintext fallback)."
        else:
            json_block["key_storage"] = "session_only"
            storage_note = (
                "Credential Manager unavailable; API key kept for this session only "
                "(tick plaintext fallback opt-in to save to settings.json)."
            )
    else:
        if clean["allow_plaintext_key_fallback"]:
            json_block["api_keys"] = keys_to_store
            json_block["key_storage"] = "plaintext_json"
            storage_note = (
                "API keys saved to settings.json (opt-in plaintext fallback)."
                if has_any_key
                else "Assistant settings saved."
            )
        else:
            json_block["key_storage"] = "session_only"
            storage_note = (
                "API key kept in memory for this session only (not written to settings.json; "
                "tick plaintext fallback opt-in if you want it saved on disk)."
                if has_any_key
                else "Assistant settings saved."
            )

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
            "llm_assist": json_block,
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
        return None, "Could not write settings.json."
    return str(p), storage_note


def strip_model_label(model_text: str) -> str:
    """Remove trailing ' [vision]' / ' [text-only]' tag from a model label."""
    if not isinstance(model_text, str):
        return ""
    return _LABEL_SUFFIX_RE.sub("", model_text).strip()


# ---- GPU VRAM detection ----

def detect_gpu_vram_gb() -> float:
    """Detected GPU total VRAM in GiB, or conservative 12.0 GiB default when unknown."""
    try:
        import torch

        if torch.cuda.is_available():
            return float(torch.cuda.get_device_properties(0).total_memory) / (1024 ** 3)
    except Exception:
        pass
    return 12.0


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
    work = im.copy()
    work.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    if work.mode != "RGB":
        work = work.convert("RGB")
    buf = io.BytesIO()
    work.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ---- Clamping & strict schema gate ----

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
                "texture_mode": "none",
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
                "texture_mode": "fast",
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
                "texture_mode": "fast",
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
            "texture_mode": "none",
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
            "texture_mode": DEFAULT_TEXTURE_MODE,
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


def steps_floor_for_goal(goal: Any) -> int:
    """Minimum ss_steps / slat_steps the assistant may recommend (higher = cleaner geometry)."""
    g = str(goal or DEFAULT_GOAL).strip().lower()
    return 8 if g == "fast_preview" else 12


def clamp_settings(
    raw: Dict[str, Any],
    goal: str = DEFAULT_GOAL,
    subject_type: str = "mixed",
    num_images: int = 1,
    vram_gb: Optional[float] = None,
    notes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Strictly allowlist and clamp settings to real app/main.py bounds.

    - Rejects/drops all unknown keys (e.g. batch overrides, file paths, re-export triggers).
    - Clamps simplify to 0.50..0.98 and quad_faces to 200..100,000.
    - Forcibly disables quad_align whenever quad_faces > 30,000.
    - Guards texture_mode near 12 GB VRAM (avoids 'quality' when VRAM <= 12.5 GB).
    """
    defaults = _goal_defaults(goal, subject_type, num_images)

    # Normalize aliases and strictly drop any key outside ALLOWED_SETTING_KEYS
    src: Dict[str, Any] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            if not isinstance(k, str):
                continue
            canon = _SETTING_ALIASES.get(k, k)
            if canon in ALLOWED_SETTING_KEYS:
                src[canon] = v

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
    if out["quad_faces"] > FEATURE_MAX_QUADS:
        out["quad_align"] = False
    out["quad_feature_angle"] = _to_float(
        src.get("quad_feature_angle"), 5.0, 90.0, 1.0, defaults["quad_feature_angle"]
    )
    out["quad_group_flat"] = _to_bool(src.get("quad_group_flat"), defaults["quad_group_flat"])
    out["quad_adaptive"] = _to_bool(src.get("quad_adaptive"), defaults["quad_adaptive"])

    out["simplify"] = _to_float(src.get("simplify"), 0.50, 0.98, 0.01, defaults["simplify"])
    # Quality floor for TRELLIS sampling steps (higher = cleaner geometry).
    # fast_preview: >= 8; every other goal (freeform_cad, print_3d, visual_render, balanced): >= 12.
    steps_floor = steps_floor_for_goal(goal)
    for key in ("ss_steps", "slat_steps"):
        raw_v = src.get(key)
        val = _to_int(raw_v, steps_floor, 50, defaults[key])
        if raw_v is not None and notes is not None:
            asked = _to_int(raw_v, -10**6, 10**6, val)
            if asked < steps_floor:
                notes.append(
                    f"Guard: {key}={asked} from the model is below the quality floor for "
                    f"{goal if isinstance(goal, str) else DEFAULT_GOAL}; clamped up to {steps_floor} "
                    f"(higher = cleaner geometry)."
                )
        out[key] = val

    bg = src.get("bg_model")
    out["bg_model"] = bg if isinstance(bg, str) and bg in BG_MODELS else defaults["bg_model"]

    out["cleanup"] = _to_bool(src.get("cleanup"), defaults["cleanup"])
    out["cleanup_shadows"] = _to_bool(src.get("cleanup_shadows"), defaults["cleanup_shadows"])
    out["cleanup_color"] = _to_bool(src.get("cleanup_color"), defaults["cleanup_color"])

    # Guard texture_mode near 12 GB VRAM
    tm = src.get("texture_mode")
    tm_val = tm.strip().lower() if isinstance(tm, str) and tm.strip().lower() in TEXTURE_MODES else defaults["texture_mode"]
    avail_vram = detect_gpu_vram_gb() if vram_gb is None else float(vram_gb)
    if tm_val == "quality" and avail_vram <= LOW_VRAM_GUARD_GB:
        tm_val = "none" if goal in ("freeform_cad", "print_3d") else "fast"
        if notes is not None:
            notes.append(
                f"Texture bake guarded to '{tm_val}' ('quality' needs ~4 GB extra VRAM; detected/guarded at {avail_vram:.1f} GB)."
            )
    out["texture_mode"] = tm_val

    if num_images > 1:
        mm = src.get("multi_image_mode")
        out["multi_image_mode"] = (
            mm if isinstance(mm, str) and mm in ("stochastic", "multidiffusion") else defaults["multi_image_mode"]
        )

    # Final assertion: output keys are strictly a subset of ALLOWED_SETTING_KEYS
    return {k: v for k, v in out.items() if k in ALLOWED_SETTING_KEYS}


def extract_json_object(text: str) -> Dict[str, Any]:
    """Extract the first valid JSON object from raw LLM text (handles fences/prose)."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty response from model.")
    cleaned = text.strip()

    fence_re = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", flags=re.DOTALL | re.IGNORECASE)
    for m in fence_re.finditer(cleaned):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass

    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass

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
    provider: str = "offline",
    model: str = "",
    vram_unloaded: Optional[bool] = None,
    vram_gb: Optional[float] = None,
    fallback_images: Optional[Sequence[Any]] = None,
) -> Recommendation:
    """Parse LLM JSON text into a safely clamped Recommendation.

    If the payload is malformed or unparseable and fallback_images is provided
    (or even without images), falls back cleanly to offline_rules without raising
    uncaught exceptions.
    """
    try:
        data = extract_json_object(text)
    except ValueError:
        if fallback_images:
            fb = analyze_offline(fallback_images, goal=goal, vram_gb=vram_gb)
            fb.summary = "Model returned malformed output; fell back to built-in offline rules. " + fb.summary
            fb.vram_unloaded = vram_unloaded
            return fb
        # Fallback with safe goal defaults even when no images were passed
        safe = clamp_settings({}, goal=goal, subject_type="mixed", num_images=num_images, vram_gb=vram_gb)
        return Recommendation(
            subject_type="mixed",
            summary="Model returned malformed output; fell back to safe built-in offline rules.",
            tips=["Check your model selection or switch to Offline (built-in) in Setup."],
            settings=safe,
            provider_used=f"{PROVIDERS['offline']} (fallback)",
            goal=goal if goal in GOALS else DEFAULT_GOAL,
            source="offline_rules",
            provider="offline",
            model="",
            vram_unloaded=vram_unloaded,
        )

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

    guard_notes: List[str] = []
    raw_settings = data.get("settings") if isinstance(data.get("settings"), dict) else data
    clamped = clamp_settings(
        raw_settings,
        goal=goal,
        subject_type=subj,
        num_images=num_images,
        vram_gb=vram_gb,
        notes=guard_notes,
    )
    tips = (tips + guard_notes)[:4]

    raw_dp = data.get("deep_pocket_risk")
    dp_risk = str(raw_dp).strip().lower() if raw_dp is not None else ""
    dp_valid = "deep_pocket_risk" in data and dp_risk in DEEP_POCKET_LEVELS
    if not dp_valid:
        dp_risk = "none"
    dp_reason = str(data.get("deep_pocket_reason") or "").strip()

    # Safety net: run the offline deep-pocket detector only when the LLM omitted
    # deep_pocket_risk or returned an invalid value. An explicit, valid "none" from the
    # vision model is honoured and never overwritten by the offline heuristic.
    if not dp_valid and fallback_images:
        try:
            off_risk, off_reason = detect_deep_pocket_risk(_prepare_pil_images(fallback_images))
            if off_risk in ("moderate", "high"):
                dp_risk, dp_reason = off_risk, off_reason
        except Exception:
            pass

    source = "offline_rules" if provider == "offline" else f"{provider}:{model or DEFAULT_MODELS.get(provider, '')}"
    return Recommendation(
        subject_type=subj,
        summary=summary,
        tips=tips,
        settings=clamped,
        provider_used=provider_used,
        goal=goal if goal in GOALS else DEFAULT_GOAL,
        source=source,
        provider=provider,
        model=model,
        vram_unloaded=vram_unloaded,
        deep_pocket_risk=dp_risk,
        deep_pocket_reason=dp_reason,
    )


# ---- Enclosed / Deep-Pocket & Thin-Feature detector ----

def _split_alpha(im: Image.Image) -> Tuple[Image.Image, Optional[np.ndarray]]:
    """Return an RGB image plus its alpha channel (uint8) when the image has real transparency."""
    alpha = None
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        a = np.asarray(rgba)[:, :, 3]
        if np.any(a < 250):
            alpha = a
        rgb = Image.new("RGB", rgba.size, (255, 255, 255))
        rgb.paste(rgba, mask=rgba.split()[3])
        return rgb, alpha
    if im.mode != "RGB":
        im = im.convert("RGB")
    return im, None


def _enclosed_background_holes(bg_like: np.ndarray) -> np.ndarray:
    """Background/transparent pixels that are completely surrounded by the foreground silhouette."""
    from scipy import ndimage

    lab, n = ndimage.label(bg_like)
    if n == 0:
        return np.zeros_like(bg_like, dtype=bool)
    border_labels = set(
        np.unique(np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]])).tolist()
    )
    border_labels.discard(0)
    holes = bg_like & ~np.isin(lab, list(border_labels))
    if holes.any():
        hl, hn = ndimage.label(holes)
        sizes = np.atleast_1d(ndimage.sum(holes, hl, range(1, hn + 1)))
        keep = [i + 1 for i, s in enumerate(sizes) if s >= 6]  # ignore speckle
        holes = np.isin(hl, keep)
    return holes


def _detect_deep_pocket_single(im: Image.Image) -> Tuple[float, Dict[str, float]]:
    """Heuristic score in [0, 1] for impellers, turbine wheels, slotted housings, gears, filigree.

    Interior pockets are *enclosed background/alpha holes* inside the foreground silhouette, never
    dark subject pixels (a black figurine such as Toothless is solid, not pocketed). Periodic radial
    slot/vane transitions are only counted between subject pixels and only when their contrast is
    strong relative to the subject's own luminance spread.
    """
    from scipy import ndimage

    rgb, alpha = _split_alpha(im)
    work = rgb.copy()
    work.thumbnail((384, 384), Image.Resampling.BILINEAR)
    arr = np.asarray(work, dtype=np.float32) / 255.0
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    h, w = lum.shape

    # Estimate backdrop colour from border pixels
    bh = max(2, int(h * 0.08))
    bw = max(2, int(w * 0.08))
    border = np.concatenate(
        [
            arr[:bh, :, :].reshape(-1, 3),
            arr[-bh:, :, :].reshape(-1, 3),
            arr[bh:-bh, :bw, :].reshape(-1, 3),
            arr[bh:-bh, -bw:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_rgb = np.median(border, axis=0)
    dist_bg = np.linalg.norm(arr - bg_rgb[None, None, :], axis=-1)
    bg_like = dist_bg <= 0.12
    if alpha is not None:
        alpha_small = np.asarray(
            Image.fromarray(alpha).resize((w, h), Image.Resampling.BILINEAR)
        )
        bg_like |= alpha_small < 128
    fg = ~bg_like
    holes = _enclosed_background_holes(bg_like)
    subj = fg | holes  # the solid silhouette, including any enclosed holes

    ys, xs = np.where(subj)
    if ys.size < 100:
        return 0.0, {"ring_transitions": 0.0, "pocket_frac": 0.0, "interior_edge_density": 0.0}

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    cy, cx = 0.5 * (y0 + y1), 0.5 * (x0 + x1)
    rad = max(12.0, 0.45 * min(y1 - y0, x1 - x0))

    # Subject's own luminance spread: contrast must be strong relative to it.
    subj_lum = lum[fg]
    spread = float(np.percentile(subj_lum, 90) - np.percentile(subj_lum, 10)) if subj_lum.size else 0.0
    contrast_thr = max(0.12, 0.30 * spread)

    # 1. Periodic radial slot / vane transitions along concentric rings (subject pixels only)
    thetas = np.linspace(0.0, 2.0 * np.pi, 180, endpoint=False)
    ring_counts: List[int] = []
    for frac in (0.38, 0.52, 0.66, 0.78):
        rr = rad * frac
        ry = np.clip(np.round(cy + rr * np.sin(thetas)).astype(int), 0, h - 1)
        rx = np.clip(np.round(cx + rr * np.cos(thetas)).astype(int), 0, w - 1)
        profile = lum[ry, rx]
        on_subj = subj[ry, rx]
        vals = profile[on_subj]
        if vals.size < 20:
            ring_counts.append(0)
            continue
        p_std = float(np.std(vals))
        if p_std <= 0.06:
            ring_counts.append(0)
            continue
        mid = float(np.mean(vals))
        hi = vals > (mid + 0.35 * p_std)
        lo = vals < (mid - 0.35 * p_std)
        if not hi.any() or not lo.any() or float(np.median(vals[hi]) - np.median(vals[lo])) < contrast_thr:
            ring_counts.append(0)
            continue
        # Count alternating high/low state switches around the circle, ignoring exterior
        # background gaps (e.g. between a figurine's open wings), which are not slots.
        state = 0
        switches = 0
        hi_full = profile > (mid + 0.35 * p_std)
        lo_full = profile < (mid - 0.35 * p_std)
        for p, s_on, a, b in zip(profile, on_subj, hi_full, lo_full):
            if not s_on:
                continue
            ns = 1 if a else (-1 if b else state)
            if state != 0 and ns != state:
                switches += 1
            state = ns
        ring_counts.append(switches)
    max_ring_switches = float(max(ring_counts)) if ring_counts else 0.0

    yy, xx = np.mgrid[0:h, 0:w]
    ell = (((yy - cy) / max(1.0, 0.48 * (y1 - y0))) ** 2 + ((xx - cx) / max(1.0, 0.48 * (x1 - x0))) ** 2) <= 1.0
    ell_count = max(1, int(np.sum(ell)))

    # 2. Interior pockets = enclosed background/alpha holes (not dark solid subject pixels)
    pocket_frac = float(np.sum(holes & ell)) / ell_count

    # 3. Interior edge density inside the subject, excluding silhouette edges against exterior background
    gx = np.abs(np.diff(lum, axis=1, prepend=lum[:, :1]))
    gy = np.abs(np.diff(lum, axis=0, prepend=lum[:1, :]))
    edge = np.hypot(gx, gy) > 0.08
    exterior_bg = bg_like & ~holes
    near_exterior = ndimage.binary_dilation(exterior_bg, iterations=2)
    interior_edge_density = float(np.sum(edge & ell & subj & ~near_exterior)) / ell_count

    ring_score = min(1.0, max(0.0, (max_ring_switches - 6.0) / 10.0))
    pocket_score = min(1.0, max(0.0, (pocket_frac - 0.015) / 0.08))
    edge_score = min(1.0, max(0.0, (interior_edge_density - 0.08) / 0.18))

    score = max(
        # Dense periodic radial slots/vanes with strong contrast are high risk on their own.
        ring_score,
        0.55 * ring_score + 0.25 * edge_score + 0.20 * pocket_score,
        pocket_score,
        0.55 * pocket_score + 0.45 * edge_score if (pocket_frac > 0.03 and interior_edge_density > 0.10) else 0.0,
    )
    return float(min(1.0, score)), {
        "ring_transitions": max_ring_switches,
        "pocket_frac": pocket_frac,
        "interior_edge_density": interior_edge_density,
    }


def detect_deep_pocket_risk(pil_images: Sequence[Image.Image]) -> Tuple[str, str]:
    """Return (risk_level, reason) for enclosed/deep-pocket and thin-feature geometry."""
    best_score = 0.0
    best_m: Dict[str, float] = {}
    for im in pil_images:
        sc, m = _detect_deep_pocket_single(im)
        if sc > best_score:
            best_score, best_m = sc, m

    if best_score >= 0.58:
        reason = (
            f"Detected dense periodic slots/pockets (radial transitions={best_m.get('ring_transitions', 0):.0f}, "
            f"interior pockets={best_m.get('pocket_frac', 0) * 100:.0f}%): typical of impellers, turbine wheels, "
            "gears, slotted housings, or fine filigree."
        )
        return "high", reason
    if best_score >= 0.36:
        reason = (
            f"Detected enclosed recesses or thin interior features "
            f"(interior pockets={best_m.get('pocket_frac', 0) * 100:.0f}%, "
            f"edge density={best_m.get('interior_edge_density', 0) * 100:.0f}%)."
        )
        return "moderate", reason
    return "none", ""


# ---- Offline built-in analyzer ----

def _analyze_single_image_metrics(im: Image.Image) -> Dict[str, float]:
    work = im.copy()
    work.thumbnail((512, 512), Image.Resampling.BILINEAR)
    arr = np.asarray(work.convert("RGB"), dtype=np.float32) / 255.0
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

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

    h, w = lum.shape
    cy0, cy1 = int(h * 0.2), int(h * 0.8)
    cx0, cx1 = int(w * 0.2), int(w * 0.8)
    center_mag = mag[cy0:cy1, cx0:cx1]
    flat_ratio = float(np.mean(center_mag < 0.012)) if center_mag.size else 0.0

    mean_lum = float(np.mean(lum))
    std_lum = float(np.std(lum))
    dark_frac = float(np.mean(lum < 0.12))
    bright_frac = float(np.mean(lum > 0.92))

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


def analyze_offline(
    images: Sequence[Any],
    goal: str = DEFAULT_GOAL,
    vram_gb: Optional[float] = None,
) -> Recommendation:
    """Fast local PIL + NumPy image analyzer (no GPU / VRAM required)."""
    goal = goal if goal in GOALS else DEFAULT_GOAL
    pil_images = _prepare_pil_images(images)
    num_images = len(pil_images)

    metrics_list = [_analyze_single_image_metrics(im) for im in pil_images]
    avg = {k: float(np.mean([m[k] for m in metrics_list])) for k in metrics_list[0]}

    sharp_norm = min(1.0, max(0.0, (avg["sharpness"] - 4.0) / 14.0))
    mech_score = 0.50 * avg["axis_aligned"] + 0.30 * sharp_norm + 0.20 * avg["flat_ratio"]

    if mech_score >= 0.56:
        subject_type = "mechanical"
    elif mech_score <= 0.38:
        subject_type = "organic"
    else:
        subject_type = "mixed"

    dp_risk, dp_reason = detect_deep_pocket_risk(pil_images)
    settings = _goal_defaults(goal, subject_type, num_images)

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

    cluttered_bg = max(m["border_std"] for m in metrics_list) > 0.16
    # Always recommend BiRefNet lite: switching to BiRefNet full triggered a surprise ~970 MB
    # first-run download. The tip below still points users at Preview cutout (and full, if needed).
    settings["bg_model"] = "birefnet-general-lite"

    guard_notes: List[str] = []
    settings = clamp_settings(
        settings, goal=goal, subject_type=subject_type, num_images=num_images, vram_gb=vram_gb, notes=guard_notes
    )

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
            f"CAD quad OBJ is enabled at {settings['quad_faces']:,} feature-aligned quads for Fusion 360 "
            "(primary CAD gate; SolidCraft import is best-effort / unverified)."
        )
    elif goal == "print_3d":
        tips.append(
            "Check Known scale (real-world mm) and enable Flatten base if the bottom needs to sit flush on the build plate."
        )
    if cluttered_bg:
        tips.append(
            "The background looks textured or busy — recommend clicking 'Preview cutout' first; "
            "if the cutout is poor, you can manually switch Background removal to BiRefNet full (birefnet-general, ~970 MB download)."
        )
    if settings["cleanup"]:
        tips.append("Enabled AI Cleanup to lift dark shadows and balance lighting before TRELLIS runs.")
    if num_images == 1:
        tips.append("For better back-side accuracy, uploading 4–8 evenly spaced photos of the same object helps TRELLIS.")
    else:
        tips.append(f"Using {settings.get('multi_image_mode', 'stochastic')} multi-image mode for {num_images} photos.")
    tips.extend(guard_notes)

    return Recommendation(
        subject_type=subject_type,
        summary=summary,
        tips=tips[:4],
        settings=settings,
        provider_used=PROVIDERS["offline"],
        goal=goal,
        source="offline_rules",
        provider="offline",
        model="",
        vram_unloaded=None,
        deep_pocket_risk=dp_risk,
        deep_pocket_reason=dp_reason,
    )


# ---- Prompt builder for vision LLMs ----

def _build_prompts(goal: str, num_images: int) -> Tuple[str, str]:
    goal = goal if goal in GOALS else DEFAULT_GOAL
    goal_label = GOALS[goal]
    goal_guidance = {
        "freeform_cad": (
            "The user wants a clean, editable freeform quad mesh primarily for Fusion 360 (Form / T-Splines), "
            "with SolidCraft treated as best-effort/unverified. Set export_quads=true, quad_align=true, "
            "quad_group_flat=true, quad_adaptive=true, and pick a clean editable quad cage count "
            "(typically 5,000-12,000 for simple/mechanical parts or 10,000-25,000 for detailed/organic forms; "
            "stay <= 30,000 so feature alignment stays active)."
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
        "You are QuokkaForm's strictly advisory Image-to-3D Settings Assistant. "
        "Inspect the uploaded photo(s) and return ONLY a single valid JSON object (no prose outside JSON).\n"
        "Also check for enclosed/deep-pocket and thin-feature risk: flag impellers, turbine wheels, "
        "slotted housings, gears/brackets, and fine filigree as deep_pocket_risk='high' (or 'moderate' "
        "for partial recesses) because TRELLIS can bridge narrow vane channels. "
        "A dark or black solid subject (e.g. a black figurine) is not a pocket: only flag "
        "deep_pocket_risk when there are real enclosed holes, slots, vanes, or thin features.\n"
        "ss_steps (Stage 1) and slat_steps (Stage 2) are TRELLIS sampling steps and must be "
        "integers in 12..35 (24..35 for CAD/print quality; higher = cleaner geometry, never below 12). "
        "Values like 2 or 4 produce under-sampled, blobby geometry.\n"
        "simplify is the fraction of faces TRELLIS removes (0.50-0.98): a LOWER simplify "
        "(e.g. 0.75-0.85) keeps MORE faces and detail, while a higher simplify (e.g. 0.95) "
        "produces a lighter mesh.\n"
        "Tips must be accurate for the workflow. For Freeform CAD editing in Fusion 360, the user "
        "imports the Quad OBJ via Create Form > Utilities > Convert > Quad Mesh to T-Splines. "
        "Do not invent tools such as 'Quad Align' and do not recommend raw 'Mesh to B-Rep' "
        "conversion of triangle meshes.\n\n"
        "Allowed JSON schema:\n"
        "{\n"
        '  "subject_type": "mechanical" | "organic" | "mixed",\n'
        '  "deep_pocket_risk": "none" | "moderate" | "high",\n'
        '  "deep_pocket_reason": "short reason if moderate/high, else empty string",\n'
        '  "summary": "1-2 plain-English sentences describing what you see and why these settings fit",\n'
        '  "tips": ["1 to 3 concise actionable tips"],\n'
        '  "settings": {\n'
        '    "hard_surface": bool,\n'
        '    "hard_surface_strength": float 0.0..1.0,\n'
        '    "export_quads": bool,\n'
        '    "quad_faces": int 200..100000 (<=30000 keeps feature alignment active),\n'
        '    "quad_align": bool,\n'
        '    "quad_feature_angle": float 5..90,\n'
        '    "quad_group_flat": bool,\n'
        '    "quad_adaptive": bool,\n'
        '    "simplify": float 0.50..0.98,\n'
        '    "ss_steps": int 12..35 (24..35 for CAD/print quality; higher = cleaner geometry, never below 12),\n'
        '    "slat_steps": int 12..35 (24..35 for CAD/print quality; higher = cleaner geometry, never below 12),\n'
        '    "bg_model": "birefnet-general-lite" | "birefnet-general" | "isnet-general-use" | "u2net",\n'
        '    "cleanup": bool,\n'
        '    "cleanup_shadows": bool,\n'
        '    "cleanup_color": bool,\n'
        '    "texture_mode": "none" | "fast" | "quality" (prefer none/fast on <=12 GB GPUs),\n'
        '    "multi_image_mode": "stochastic" | "multidiffusion"\n'
        "  }\n"
        "}"
    )

    user_prompt = (
        f"Target workflow: {goal_label}.\n"
        f"{goal_guidance}\n"
        f"Number of input photos: {num_images}.\n"
        "Inspect the subject geometry, enclosed pockets/thin vanes, lighting/shadows, and background clutter, "
        "then return ONLY the JSON object."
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
        msg = redact_secrets(f"HTTP {e.code}" + (f": {detail}" if detail else ""))
        raise RuntimeError(msg) from None
    except urllib.error.URLError as e:
        raise RuntimeError(redact_secrets(f"Connection failed: {e.reason}")) from None


# ---- Ollama helpers & deterministic VRAM unload ----

def is_ollama_vision_model(name: str, show_info: Optional[Dict[str, Any]] = None) -> bool:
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

    results.sort(key=lambda m: (not m["vision"], m["name"].lower()))
    return results


def ensure_ollama_unloaded(
    base_url: str = DEFAULT_OLLAMA_URL,
    model: Optional[str] = None,
    timeout: int = 5,
    max_polls: int = 3,
    poll_interval_s: float = 0.25,
) -> bool:
    """Deterministically verify Ollama has unloaded model(s) from VRAM and flush CUDA cache."""
    base = (base_url or DEFAULT_OLLAMA_URL).strip().rstrip("/")
    clean_model = strip_model_label(model or "")
    unloaded = True
    try:
        for attempt in range(max(1, max_polls)):
            ps = _http_json(f"{base}/api/ps", method="GET", timeout=timeout)
            running = ps.get("models") if isinstance(ps, dict) else []
            running_names = [
                str(m.get("name") or m.get("model") or "").strip()
                for m in (running or [])
                if isinstance(m, dict)
            ]
            still_loaded = (
                [n for n in running_names if n == clean_model or n.startswith(clean_model + ":")]
                if clean_model
                else [n for n in running_names if n]
            )
            if not still_loaded:
                unloaded = True
                break
            # Explicitly nudge Ollama to unload any remaining model
            for name in still_loaded:
                try:
                    _http_json(
                        f"{base}/api/generate",
                        method="POST",
                        payload={"model": name, "keep_alive": 0, "prompt": ""},
                        timeout=timeout,
                    )
                except RuntimeError:
                    pass
            unloaded = False
            if attempt + 1 < max_polls and poll_interval_s > 0:
                time.sleep(poll_interval_s)
    except RuntimeError:
        # If /api/ps is unreachable after keep_alive=0, we still flush CUDA locally
        unloaded = False

    gc.collect()
    runtime.free_cuda()
    _LAST_OLLAMA_SESSION["unloaded"] = unloaded
    return unloaded


def prepare_vram_for_trellis() -> Optional[bool]:
    """Ensure Ollama is unloaded and CUDA cache is flushed before TRELLIS allocates GPU memory."""
    if _LAST_OLLAMA_SESSION.get("used"):
        unloaded = ensure_ollama_unloaded(
            base_url=_LAST_OLLAMA_SESSION.get("base_url") or DEFAULT_OLLAMA_URL,
            model=_LAST_OLLAMA_SESSION.get("model") or None,
        )
        _LAST_OLLAMA_SESSION["used"] = False
        return unloaded
    gc.collect()
    runtime.free_cuda()
    return None


def analyze_with_ollama(
    images: Sequence[Any],
    model: str,
    base_url: str = DEFAULT_OLLAMA_URL,
    goal: str = DEFAULT_GOAL,
    timeout: int = DEFAULT_TIMEOUT_S,
    vram_gb: Optional[float] = None,
) -> Recommendation:
    """Analyze image(s) with Local Ollama, always sending keep_alive=0 + /api/ps unload check."""
    pil_images = _prepare_pil_images(images)
    clean_model = strip_model_label(model) or DEFAULT_MODELS["ollama"]
    base = (base_url or DEFAULT_OLLAMA_URL).strip().rstrip("/")
    b64_images = [encode_image_jpeg_b64(im) for im in pil_images]
    system_prompt, user_prompt = _build_prompts(goal, len(pil_images))

    payload = {
        "model": clean_model,
        "stream": False,
        "keep_alive": 0,
        # Disable hidden "thinking" tokens on Qwen 3 / 3.5 (and other thinking models) so the
        # vision scan returns structured JSON in a few seconds instead of stalling.
        "think": False,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt, "images": b64_images},
        ],
    }
    _LAST_OLLAMA_SESSION.update({"used": True, "base_url": base, "model": clean_model, "unloaded": None})
    try:
        resp = _http_json(f"{base}/api/chat", method="POST", payload=payload, timeout=timeout)
    finally:
        vram_unloaded = ensure_ollama_unloaded(base_url=base, model=clean_model)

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
        provider="ollama",
        model=clean_model,
        vram_unloaded=vram_unloaded,
        vram_gb=vram_gb,
        fallback_images=pil_images,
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
    vram_gb: Optional[float] = None,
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
        provider=provider_key,
        model=clean_model,
        vram_gb=vram_gb,
        fallback_images=pil_images,
    )


def analyze_with_openai(
    images: Sequence[Any],
    api_key: str,
    model: str = DEFAULT_MODELS["openai"],
    goal: str = DEFAULT_GOAL,
    timeout: int = DEFAULT_TIMEOUT_S,
    vram_gb: Optional[float] = None,
) -> Recommendation:
    return _analyze_openai_compatible(
        "https://api.openai.com/v1/chat/completions", "openai", api_key, model, images,
        goal=goal, timeout=timeout, vram_gb=vram_gb,
    )


def analyze_with_claude(
    images: Sequence[Any],
    api_key: str,
    model: str = DEFAULT_MODELS["claude"],
    goal: str = DEFAULT_GOAL,
    timeout: int = DEFAULT_TIMEOUT_S,
    vram_gb: Optional[float] = None,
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
                "source": {"type": "base64", "media_type": "image/jpeg", "data": encode_image_jpeg_b64(im)},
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
        headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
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
        provider="claude",
        model=clean_model,
        vram_gb=vram_gb,
        fallback_images=pil_images,
    )


def analyze_with_gemini(
    images: Sequence[Any],
    api_key: str,
    model: str = DEFAULT_MODELS["gemini"],
    goal: str = DEFAULT_GOAL,
    timeout: int = DEFAULT_TIMEOUT_S,
    vram_gb: Optional[float] = None,
) -> Recommendation:
    key = (api_key or "").strip()
    if not key:
        raise ValueError("Enter your Gemini (Google) API key in the Setup tab first.")
    pil_images = _prepare_pil_images(images)
    clean_model = strip_model_label(model) or DEFAULT_MODELS["gemini"]
    system_prompt, user_prompt = _build_prompts(goal, len(pil_images))

    parts: List[Dict[str, Any]] = [{"text": user_prompt}]
    for im in pil_images:
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": encode_image_jpeg_b64(im)}})

    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"temperature": 0.2},
    }
    safe_model = urllib.parse.quote(clean_model, safe="")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{safe_model}:generateContent"
    resp = _http_json(url, method="POST", payload=payload, headers={"x-goog-api-key": key}, timeout=timeout)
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
        provider="gemini",
        model=clean_model,
        vram_gb=vram_gb,
        fallback_images=pil_images,
    )


# ---- Unified entrypoints ----

def _analyze_images(
    images: Sequence[Any],
    config: Optional[Dict[str, Any]] = None,
    goal: str = DEFAULT_GOAL,
    timeout: int = DEFAULT_TIMEOUT_S,
    vram_gb: Optional[float] = None,
) -> Recommendation:
    """Dispatch image analysis to the configured provider with safe fallback."""
    cfg = _sanitize_config(config if config is not None else load_config())
    provider = cfg["provider"]
    model = cfg["models"].get(provider, DEFAULT_MODELS.get(provider, ""))

    if provider == "offline":
        return analyze_offline(images, goal=goal, vram_gb=vram_gb)
    if provider == "ollama":
        return analyze_with_ollama(
            images, model=model, base_url=cfg["ollama_url"], goal=goal, timeout=timeout, vram_gb=vram_gb
        )
    api_key = cfg["api_keys"].get(provider, "")
    if provider == "openai":
        return analyze_with_openai(images, api_key=api_key, model=model, goal=goal, timeout=timeout, vram_gb=vram_gb)
    if provider == "claude":
        return analyze_with_claude(images, api_key=api_key, model=model, goal=goal, timeout=timeout, vram_gb=vram_gb)
    if provider == "gemini":
        return analyze_with_gemini(images, api_key=api_key, model=model, goal=goal, timeout=timeout, vram_gb=vram_gb)
    return analyze_offline(images, goal=goal, vram_gb=vram_gb)


def analyze_images(
    images: Sequence[Any],
    config: Optional[Dict[str, Any]] = None,
    goal: str = DEFAULT_GOAL,
    timeout: int = DEFAULT_TIMEOUT_S,
    vram_gb: Optional[float] = None,
) -> Recommendation:
    """Recommend settings and flag duplicate photos before the user generates."""
    rec = _analyze_images(images, config=config, goal=goal, timeout=timeout, vram_gb=vram_gb)
    from . import views

    items = list(images or [])
    if len(items) > 1:
        try:
            loaded = []
            for i, item in enumerate(items[:views.MAX_INPUT_IMAGES]):
                if isinstance(item, (Image.Image, str, os.PathLike)):
                    loaded.append((i, _prepare_pil_images([item], max_images=1)[0]))
            if len(loaded) > 1:
                kept = views.distinct_views([im for _, im in loaded])
                note = views.duplicate_view_note(len(loaded), kept, [i for i, _ in loaded])
                if note and note not in rec.tips:
                    rec.tips = [note] + list(rec.tips)
        except (OSError, ValueError):
            pass  # An optional duplicate check must not prevent recommendations.
    return rec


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
            return False, redact_secrets(f"Could not reach Ollama at `{base}` ({e}). Make sure Ollama is running.")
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
            return False, f"Connected to Ollama, but `{chosen}` is text-only and cannot scan photos.{hint}"
        if vision_models:
            return True, f"Connected to Ollama at `{base}` ({len(models)} installed; vision models: {', '.join(vision_models[:4])})."
        return (
            False,
            f"Connected to Ollama at `{base}` ({len(models)} model(s)), but none are vision-capable. "
            "Pull a vision model like `qwen3.5:4b`.",
        )

    api_key = cfg["api_keys"].get(provider, "")
    if not api_key:
        return False, f"No API key entered for {PROVIDERS[provider]}."

    try:
        if provider == "openai":
            _http_json("https://api.openai.com/v1/models", method="GET", headers={"Authorization": f"Bearer {api_key}"}, timeout=timeout)
        elif provider == "claude":
            _http_json("https://api.anthropic.com/v1/models", method="GET", headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"}, timeout=timeout)
        elif provider == "gemini":
            _http_json("https://generativelanguage.googleapis.com/v1beta/models", method="GET", headers={"x-goog-api-key": api_key}, timeout=timeout)
    except RuntimeError as e:
        return False, redact_secrets(f"{PROVIDERS[provider]} connection failed ({e}). Check your API key and internet connection.")

    chosen_model = cfg["models"].get(provider, DEFAULT_MODELS[provider])
    return True, f"Connected to {PROVIDERS[provider]} (model: `{chosen_model}`)."


# ---- Display formatting ----

def format_recommendation_md(rec: Recommendation, applied: bool = False) -> str:
    """Format a Recommendation as clean Markdown (never includes secrets)."""
    s = rec.settings
    goal_label = GOALS.get(rec.goal, GOALS[DEFAULT_GOAL])
    lines = [
        f"**Detected:** {rec.subject_type.capitalize()} &nbsp;|&nbsp; **Workflow:** {goal_label} "
        f"&nbsp;|&nbsp; **Source:** `{rec.source}`",
        "",
        rec.summary,
    ]
    if rec.deep_pocket_risk in ("moderate", "high"):
        badge = "HIGH" if rec.deep_pocket_risk == "high" else "MODERATE"
        lines.extend(
            [
                "",
                f"⚠️ **Enclosed / Deep-Pocket & Thin-Feature Risk ({badge}):** "
                + (f"{rec.deep_pocket_reason} " if rec.deep_pocket_reason else "")
                + deep_pocket_guidance(
                    rec.deep_pocket_risk, rec.deep_pocket_reason, rec.subject_type, rec.summary
                ),
            ]
        )
    lines.extend(
        [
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
            f"simplify {s.get('simplify', 0.95):.2f}, texture bake `{s.get('texture_mode', DEFAULT_TEXTURE_MODE)}`",
            f"- **Background & cleanup:** `{s.get('bg_model', DEFAULT_BG_MODEL)}`, "
            f"AI Cleanup {'On' if s.get('cleanup') else 'Off'}",
        ]
    )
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
    return redact_secrets("\n".join(lines))


# ---------------------------------------------------------------------------
# 2D Extrude & Inlay Studio — AI Settings Helper
# ---------------------------------------------------------------------------
# Strict allowlist of 2D Extrude controls (app/main.py) the assistant may recommend/apply.
EXTRUDE2D_APPLY_KEYS: Tuple[str, ...] = (
    "mode",
    "mask_source",
    "mask_threshold",
    "mask_smooth_px",
    "min_speckle_mm2",
    "backing_enabled",
    "backing_thickness_mm",
    "backing_margin_mm",
    "num_layers",
    "layer_step_mm",
    "base_thickness_mm",
    "height_direction",
    "clearance_mm",
    "simplify_mm",
)
EXTRUDE2D_ALLOWED_KEYS = frozenset(EXTRUDE2D_APPLY_KEYS)
_EXTRUDE2D_ALIASES: Dict[str, str] = {
    "threshold": "mask_threshold",
    "mask_thr": "mask_threshold",
    "smooth_px": "mask_smooth_px",
    "speckle_mm2": "min_speckle_mm2",
    "backing": "backing_enabled",
    "layers": "num_layers",
    "height_tiers": "num_layers",
    "direction": "height_direction",
}
EXTRUDE2D_MODES = ("silhouette", "inlay", "multilayer")
EXTRUDE2D_MASK_SOURCES = ("auto_bg", "alpha", "dark_on_light", "light_on_dark")
EXTRUDE2D_HEIGHT_DIRECTIONS = ("dark_raised", "light_raised")
EXTRUDE2D_GOALS: Dict[str, str] = {
    "auto": "Auto (pick the best 2D mode for this image)",
    "ornament": "Silhouette / ornament / keychain",
    "inlay": "2-part inlay (base + insert)",
    "colour_swap": "Multi-layer colour-swap relief",
}
DEFAULT_EXTRUDE2D_GOAL = "auto"

EXTRUDE2D_PARAMETER_DIRECTIONS: Dict[str, str] = {
    "mask_threshold": (
        "0-255 cutoff: alpha keeps pixels >= threshold; dark_on_light keeps luma < threshold; "
        "light_on_dark keeps luma > threshold."
    ),
    "mask_smooth_px": "Higher = softer, rounder mask edges (0 = off).",
    "min_speckle_mm2": "Higher = more small fragments/micro-holes removed (0 = off, keeps thin strokes).",
    "simplify_mm": "Lower = finer detail and more vertices (0 = no simplification).",
    "num_layers": "Higher = more filament-swap height tiers (2-6, including the base tier).",
    "height_direction": (
        "dark_raised = darker tones stand higher (dark text/outlines on light art); "
        "light_raised = lighter tones stand higher (bright details on dark art)."
    ),
    "clearance_mm": "Positive = total per-wall radial gap: female +clearance/2 outward, male -clearance/2 inward.",
    "backing_thickness_mm": "0 = no backing plate; higher = thicker unified plate under silhouette/multilayer.",
}


def _extrude2d_defaults() -> Dict[str, Any]:
    return {
        "mode": "silhouette",
        "mask_source": "dark_on_light",
        "mask_threshold": 128,
        "mask_smooth_px": 0.5,
        "min_speckle_mm2": 0.0,
        "backing_enabled": False,
        "backing_thickness_mm": 0.0,
        "backing_margin_mm": 2.0,
        "num_layers": 3,
        "layer_step_mm": 1.0,
        "base_thickness_mm": 5.0,
        "height_direction": "dark_raised",
        "clearance_mm": 0.20,
        "simplify_mm": 0.05,
    }


def clamp_2d_settings(
    raw: Dict[str, Any],
    defaults: Optional[Dict[str, Any]] = None,
    notes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Strictly allowlist + clamp 2D Extrude recommendations to real UI bounds.

    Unknown keys (file paths, export triggers, 3D-only keys) are dropped. Directions:
    simplify_mm lower = more detail; num_layers higher = more tiers; min_speckle_mm2
    higher = more fragments removed; mask_smooth_px higher = softer edges.
    """
    d = dict(_extrude2d_defaults())
    if isinstance(defaults, dict):
        d.update({k: v for k, v in defaults.items() if k in EXTRUDE2D_ALLOWED_KEYS})
    src: Dict[str, Any] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            if not isinstance(k, str):
                continue
            canon = _EXTRUDE2D_ALIASES.get(k.strip().lower(), k.strip().lower())
            if canon in EXTRUDE2D_ALLOWED_KEYS:
                src[canon] = v

    def _choice(key: str, allowed: Tuple[str, ...]) -> str:
        v = src.get(key)
        if isinstance(v, str):
            vv = v.strip().lower().replace("-", "_").replace(" ", "_")
            if vv in allowed:
                return vv
            if notes is not None and v.strip():
                notes.append(f"Ignored unsupported {key}={v!r}; kept {d[key]}.")
        return d[key]

    out: Dict[str, Any] = {}
    out["mode"] = _choice("mode", EXTRUDE2D_MODES)
    out["mask_source"] = _choice("mask_source", EXTRUDE2D_MASK_SOURCES)
    out["mask_threshold"] = _to_int(src.get("mask_threshold"), 1, 254, d["mask_threshold"])
    def _raw_num(key: str) -> Optional[float]:
        v = src.get(key)
        if v is None or isinstance(v, bool):
            return None
        try:
            f = float(v)
            return f if f == f else None
        except (TypeError, ValueError):
            return None

    raw_smooth = _raw_num("mask_smooth_px")
    out["mask_smooth_px"] = _to_float(src.get("mask_smooth_px"), 0.0, 2.5, 0.5, d["mask_smooth_px"])
    if notes is not None and raw_smooth is not None and raw_smooth > 2.5 + 1e-9:
        notes.append(
            f"Clamped mask_smooth_px from {raw_smooth:g} to {out['mask_smooth_px']:g} px "
            "(safe range 0.0-2.5 px; higher = softer edges)."
        )

    raw_speckle = _raw_num("min_speckle_mm2")
    out["min_speckle_mm2"] = _to_float(src.get("min_speckle_mm2"), 0.0, 1.5, 0.0, d["min_speckle_mm2"])
    if notes is not None and raw_speckle is not None and raw_speckle > 1.5 + 1e-9:
        notes.append(
            f"Clamped min_speckle_mm2 from {raw_speckle:g} to {out['min_speckle_mm2']:g} mm^2 "
            "(safe range 0.0-1.5 mm^2 so thin lettering is preserved; higher = more fragments removed)."
        )

    out["backing_enabled"] = _to_bool(src.get("backing_enabled"), d["backing_enabled"])
    raw_backing = _raw_num("backing_thickness_mm")
    out["backing_margin_mm"] = _to_float(src.get("backing_margin_mm"), 0.0, 15.0, 0.0, d["backing_margin_mm"])
    if not out["backing_enabled"]:
        out["backing_thickness_mm"] = 0.0
    else:
        if raw_backing is None or raw_backing <= 0.0:
            out["backing_thickness_mm"] = 1.8
        else:
            out["backing_thickness_mm"] = _to_float(raw_backing, 0.8, 3.5, 0.0, 1.8)
            if notes is not None and (raw_backing > 3.5 + 1e-9 or raw_backing < 0.8 - 1e-9):
                notes.append(
                    f"Clamped backing_thickness_mm from {raw_backing:g} to {out['backing_thickness_mm']:g} mm "
                    "(safe range 0.8-3.5 mm when backing is enabled; higher = thicker plate)."
                )

    out["num_layers"] = _to_int(src.get("num_layers"), 2, 6, d["num_layers"])
    out["layer_step_mm"] = _to_float(src.get("layer_step_mm"), 0.4, 10.0, 0.0, d["layer_step_mm"])
    out["base_thickness_mm"] = _to_float(src.get("base_thickness_mm"), 0.8, 50.0, 0.0, d["base_thickness_mm"])
    out["height_direction"] = _choice("height_direction", EXTRUDE2D_HEIGHT_DIRECTIONS)
    out["clearance_mm"] = _to_float(src.get("clearance_mm"), 0.0, 2.0, 0.05, d["clearance_mm"])

    raw_simp = _raw_num("simplify_mm")
    out["simplify_mm"] = _to_float(src.get("simplify_mm"), 0.02, 0.25, 0.0, d["simplify_mm"])
    if notes is not None and raw_simp is not None and (raw_simp > 0.25 + 1e-9 or raw_simp < 0.02 - 1e-9):
        notes.append(
            f"Clamped simplify_mm from {raw_simp:g} to {out['simplify_mm']:g} mm "
            "(safe range 0.02-0.25 mm; lower = finer detail)."
        )
    return {k: out[k] for k in EXTRUDE2D_APPLY_KEYS}


@dataclass
class Extrude2DRecommendation:
    image_type: str
    summary: str
    tips: List[str]
    warnings: List[str]
    settings: Dict[str, Any]
    provider_used: str
    goal: str = DEFAULT_EXTRUDE2D_GOAL
    source: str = "offline_rules"
    provider: str = "offline"
    model: str = ""
    vram_unloaded: Optional[bool] = None
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Extrude2DRecommendation":
        return cls(
            image_type=str(data.get("image_type", "graphic")),
            summary=str(data.get("summary", "")),
            tips=[str(t) for t in (data.get("tips") or [])],
            warnings=[str(t) for t in (data.get("warnings") or [])],
            settings=dict(data.get("settings") or {}),
            provider_used=str(data.get("provider_used", PROVIDERS["offline"])),
            goal=str(data.get("goal", DEFAULT_EXTRUDE2D_GOAL)),
            source=str(data.get("source", "offline_rules")),
            provider=str(data.get("provider", "offline")),
            model=str(data.get("model", "")),
            vram_unloaded=data.get("vram_unloaded"),
            metrics=dict(data.get("metrics") or {}),
        )


def _2d_metrics(image: Any) -> Dict[str, Any]:
    """Inspect alpha, background brightness, stroke density, colour richness (pure local CPU)."""
    if isinstance(image, (str, os.PathLike)):
        image = Image.open(image)
    if not isinstance(image, Image.Image):
        raise ValueError("Upload a 2D image, logo, or PNG first.")
    rgba = image.convert("RGBA")
    rgba.thumbnail((512, 512), Image.Resampling.BILINEAR)
    arr = np.asarray(rgba, dtype=np.float32)
    rgb = arr[:, :, :3] / 255.0
    alpha = arr[:, :, 3]
    h, w = alpha.shape
    has_alpha = bool(alpha.min() < 250)
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    bh = max(2, int(h * 0.06))
    bw = max(2, int(w * 0.06))
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:bh, :] = True
    border_mask[-bh:, :] = True
    border_mask[:, :bw] = True
    border_mask[:, -bw:] = True

    if has_alpha:
        fg = alpha >= 128
        bg_lum = float(np.median(lum[~fg])) if np.any(~fg) else 1.0
        border_std = 0.0
    else:
        border_rgb = rgb[border_mask]
        border_std = float(np.mean(np.std(border_rgb, axis=0)))
        bg_lum = float(np.median(lum[border_mask]))
        border_col = np.median(border_rgb, axis=0)
        dist = np.linalg.norm(rgb - border_col[None, None, :], axis=2)
        fg = dist > 0.18
    if fg.mean() < 0.01 or fg.mean() > 0.98:
        fg = np.ones((h, w), dtype=bool) if not has_alpha else fg

    fg_lum = lum[fg] if np.any(fg) else lum.ravel()
    fg_rgb = rgb[fg] if np.any(fg) else rgb.reshape(-1, 3)
    # Colour richness: unique quantised colours inside the foreground.
    q = (fg_rgb * 7).astype(np.int32)
    codes = q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2]
    uniq = int(len(np.unique(codes)))
    sat = (fg_rgb.max(axis=1) - fg_rgb.min(axis=1))
    # Shading: fraction of foreground with mid gradients (smooth shading rather than flat fills).
    gy, gx = np.gradient(lum)
    mag = np.hypot(gx, gy)
    fg_mag = mag[fg] if np.any(fg) else mag.ravel()
    smooth_grad = float(np.mean((fg_mag > 0.01) & (fg_mag < 0.12)))
    edge_density = float(np.mean(fg_mag > 0.15))
    lum_std = float(np.std(fg_lum))
    dark_frac = float(np.mean(fg_lum < 0.30))
    light_frac = float(np.mean(fg_lum > 0.75))
    # Tonal levels: histogram peaks
    hist, _ = np.histogram(fg_lum, bins=16, range=(0.0, 1.0))
    hist = hist / max(hist.sum(), 1)
    tonal_levels = int(np.sum(hist > 0.04))

    return {
        "has_alpha": has_alpha,
        "fg_fraction": round(float(fg.mean()), 4),
        "bg_luminance": round(bg_lum, 4),
        "border_std": round(border_std, 4),
        "unique_colours": uniq,
        "mean_saturation": round(float(np.mean(sat)), 4),
        "shading_fraction": round(smooth_grad, 4),
        "edge_density": round(edge_density, 4),
        "fg_lum_std": round(lum_std, 4),
        "dark_fraction": round(dark_frac, 4),
        "light_fraction": round(light_frac, 4),
        "tonal_levels": tonal_levels,
        "fg_median_lum": round(float(np.median(fg_lum)), 4),
    }


def analyze_2d_offline(image: Any, goal: str = DEFAULT_EXTRUDE2D_GOAL) -> Extrude2DRecommendation:
    """Offline rule-based 2D Extrude recommendation (no network, no keys, no GPU)."""
    m = _2d_metrics(image)
    goal = goal if goal in EXTRUDE2D_GOALS else DEFAULT_EXTRUDE2D_GOAL
    s = _extrude2d_defaults()
    tips: List[str] = []
    warnings: List[str] = []

    # Mask source
    if m["has_alpha"]:
        s["mask_source"] = "alpha"
        s["mask_threshold"] = 128
    elif m["border_std"] > 0.08:
        s["mask_source"] = "auto_bg"
        s["mask_threshold"] = 128
        tips.append("Background looks busy/uneven, so Auto background removal is safer than a luminance threshold.")
    elif m["bg_luminance"] >= 0.5:
        s["mask_source"] = "dark_on_light"
        s["mask_threshold"] = 200 if m["fg_median_lum"] > 0.6 else 128
    else:
        s["mask_source"] = "light_on_dark"
        s["mask_threshold"] = 80

    shaded = m["unique_colours"] >= 20 and m["shading_fraction"] > 0.25 and m["fg_lum_std"] > 0.09
    flat_graphic = m["unique_colours"] <= 24 or m["tonal_levels"] <= 4
    line_art = m["edge_density"] > 0.03 and flat_graphic

    if shaded:
        image_type = "shaded_photo"
    elif line_art:
        image_type = "line_art"
    elif flat_graphic:
        image_type = "flat_graphic"
    else:
        image_type = "tonal_graphic"

    # Mode
    if goal == "ornament":
        s["mode"] = "silhouette"
    elif goal == "inlay":
        s["mode"] = "inlay"
    elif goal == "colour_swap":
        s["mode"] = "multilayer"
    elif image_type in ("line_art", "tonal_graphic", "shaded_photo"):
        s["mode"] = "multilayer"
    else:
        s["mode"] = "silhouette"

    # Height direction: dark details on a lighter foreground -> dark_raised.
    if m["fg_median_lum"] < 0.4 and m["light_fraction"] > m["dark_fraction"] * 0.5 and m["light_fraction"] > 0.05:
        s["height_direction"] = "light_raised"
    else:
        s["height_direction"] = "dark_raised"

    if s["mode"] == "multilayer":
        if shaded:
            s["num_layers"] = 5
        elif m["tonal_levels"] >= 5:
            s["num_layers"] = 4
        else:
            s["num_layers"] = 3
        s["layer_step_mm"] = 0.8
        s["base_thickness_mm"] = 3.0
        s["simplify_mm"] = 0.05
        s["mask_smooth_px"] = 0.5
        s["min_speckle_mm2"] = 0.0
        s["backing_enabled"] = True
        s["backing_thickness_mm"] = 2.0
        tips.append(
            "Height direction: "
            + ("dark_raised (darker tones stand higher) suits dark text/outlines on light artwork."
               if s["height_direction"] == "dark_raised"
               else "light_raised (lighter tones stand higher) suits bright details on dark artwork.")
        )
        tips.append("Keep speckle cleanup at 0 mm² and simplify low (0.05 mm) so thin text and line strokes survive.")
    elif s["mode"] == "inlay":
        s["clearance_mm"] = 0.20
        s["base_thickness_mm"] = 5.0
        tips.append("clearance_mm 0.20 = standard press fit (female +0.10 outward, male -0.10 inward per wall).")
    else:
        s["backing_enabled"] = True
        s["backing_thickness_mm"] = 2.0
        tips.append("A thin backing plate ties floating islands or lettering into one printable piece.")

    if shaded:
        warnings.append(
            "This looks like a heavily shaded full-colour image. Flat 2D height tiers can only approximate "
            "shading; for a sculptural result try multi-view 3D on the Create tab instead."
        )
    if image_type == "line_art":
        tips.append("Line art / text: multilayer with dark_raised puts the dark strokes on the top tier.")

    summary = {
        "shaded_photo": "Shaded full-colour image detected",
        "line_art": "Line art / text graphic detected",
        "flat_graphic": "Flat-colour graphic or logo detected",
        "tonal_graphic": "Tonal graphic with several brightness levels detected",
    }[image_type] + f"; suggesting {s['mode']} mode."

    return Extrude2DRecommendation(
        image_type=image_type,
        summary=summary,
        tips=tips,
        warnings=warnings,
        settings=clamp_2d_settings(s),
        provider_used=PROVIDERS["offline"],
        goal=goal,
        source="offline_rules",
        provider="offline",
        metrics=m,
    )


def _build_2d_prompts(goal: str) -> Tuple[str, str]:
    goal = goal if goal in EXTRUDE2D_GOALS else DEFAULT_EXTRUDE2D_GOAL
    system_prompt = (
        "You are QuokkaForm's strictly advisory 2D Extrude & Inlay Studio settings assistant. "
        "Inspect the uploaded 2D image and return ONLY one valid JSON object.\n"
        "Modes: silhouette (flat extrusion of the outline), inlay (2-part base + insert), "
        "multilayer (luminance height tiers for filament colour swaps).\n"
        "height_direction: 'dark_raised' = darker tones stand HIGHER (dark text/outlines on light art); "
        "'light_raised' = lighter tones stand HIGHER (bright details on dark art).\n"
        "simplify_mm: LOWER = finer detail (strictly 0.02-0.25 mm, default 0.05). num_layers: 2-6, higher = more tiers. "
        "min_speckle_mm2: strictly 0.0-1.5 mm^2 (higher = more small fragments removed; keep 0 to preserve thin text). "
        "mask_smooth_px: strictly 0.0-2.5 px (higher = softer edges, default 0.5). "
        "backing_thickness_mm: strictly 0.8-3.5 mm when backing_enabled is true (default 1.8), 0 when disabled.\n"
        "If the image is a heavily shaded full-colour photo or figurine, say so in warnings and suggest "
        "the 3D Create tab may look better than flat 2D tiers.\n"
        "Schema: {\"image_type\": \"flat_graphic\"|\"line_art\"|\"tonal_graphic\"|\"shaded_photo\", "
        "\"summary\": str, \"tips\": [str], \"warnings\": [str], \"settings\": {"
        "\"mode\": \"silhouette\"|\"inlay\"|\"multilayer\", "
        "\"mask_source\": \"auto_bg\"|\"alpha\"|\"dark_on_light\"|\"light_on_dark\", "
        "\"mask_threshold\": int 1..254, \"mask_smooth_px\": float 0..2.5, \"min_speckle_mm2\": float 0..1.5, "
        "\"backing_enabled\": bool, \"backing_thickness_mm\": float 0.8..3.5 (or 0 if disabled), \"backing_margin_mm\": float 0..15, "
        "\"num_layers\": int 2..6, \"layer_step_mm\": float 0.4..10, \"base_thickness_mm\": float 0.8..50, "
        "\"height_direction\": \"dark_raised\"|\"light_raised\", \"clearance_mm\": float 0..2, "
        "\"simplify_mm\": float 0.02..0.25}}"
    )
    user_prompt = (
        f"Goal: {EXTRUDE2D_GOALS[goal]}.\n"
        "Inspect background, alpha, colours, shading, thin text/linework, then return ONLY the JSON object."
    )
    return system_prompt, user_prompt


def _parse_2d_json(
    text: str,
    image: Any,
    provider: str,
    model: str,
    goal: str,
    vram_unloaded: Optional[bool] = None,
) -> Extrude2DRecommendation:
    offline = analyze_2d_offline(image, goal=goal)
    try:
        data = extract_json_object(text)
    except ValueError:
        offline.summary = "Model returned malformed output; fell back to built-in offline rules. " + offline.summary
        offline.vram_unloaded = vram_unloaded
        return offline
    notes: List[str] = []
    raw_settings = data.get("settings") if isinstance(data.get("settings"), dict) else data
    merged = dict(offline.settings)
    if isinstance(raw_settings, dict):
        for k, v in raw_settings.items():
            if isinstance(k, str):
                merged[_EXTRUDE2D_ALIASES.get(k.strip().lower(), k.strip().lower())] = v
    settings = clamp_2d_settings(merged, defaults=offline.settings, notes=notes)

    def _list(key: str) -> List[str]:
        v = data.get(key)
        if isinstance(v, list):
            return [str(t).strip() for t in v if str(t).strip()]
        if isinstance(v, str) and v.strip():
            return [v.strip()]
        return []

    tips = _list("tips") or list(offline.tips)
    warnings = _list("warnings")
    # Keep the offline shaded-photo flag even if the model omits it.
    for w in offline.warnings:
        if w not in warnings:
            warnings.append(w)
    image_type = str(data.get("image_type") or offline.image_type).strip().lower()
    summary = str(data.get("summary") or "").strip() or offline.summary
    label = PROVIDERS.get(provider, provider)
    return Extrude2DRecommendation(
        image_type=image_type,
        summary=summary,
        tips=(tips + notes)[:5],
        warnings=warnings[:4],
        settings=settings,
        provider_used=f"{label} ({model})" if model else label,
        goal=goal if goal in EXTRUDE2D_GOALS else DEFAULT_EXTRUDE2D_GOAL,
        source=f"{provider}:{model or DEFAULT_MODELS.get(provider, '')}",
        provider=provider,
        model=model,
        vram_unloaded=vram_unloaded,
        metrics=offline.metrics,
    )


def _call_2d_provider(
    provider: str,
    cfg: Dict[str, Any],
    model: str,
    image: Image.Image,
    goal: str,
    timeout: int,
) -> Tuple[str, Optional[bool]]:
    """Send the 2D prompt to a configured provider; returns (text, vram_unloaded)."""
    system_prompt, user_prompt = _build_2d_prompts(goal)
    b64 = encode_image_jpeg_b64(image)
    if provider == "ollama":
        base = (cfg.get("ollama_url") or DEFAULT_OLLAMA_URL).strip().rstrip("/")
        payload = {
            "model": model,
            "stream": False,
            "keep_alive": 0,
            "think": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt, "images": [b64]},
            ],
        }
        _LAST_OLLAMA_SESSION.update({"used": True, "base_url": base, "model": model, "unloaded": None})
        try:
            resp = _http_json(f"{base}/api/chat", method="POST", payload=payload, timeout=timeout)
        finally:
            unloaded = ensure_ollama_unloaded(base_url=base, model=model)
        msg = resp.get("message") if isinstance(resp, dict) else None
        text = str(msg.get("content") or "") if isinstance(msg, dict) else ""
        return text, unloaded

    key = (cfg.get("api_keys", {}).get(provider, "") or "").strip()
    if not key:
        raise ValueError(f"Enter your {PROVIDERS.get(provider, provider)} API key in the Setup tab first.")
    if provider == "openai":
        payload = {
            "model": model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ]},
            ],
        }
        resp = _http_json("https://api.openai.com/v1/chat/completions", method="POST", payload=payload,
                          headers={"Authorization": f"Bearer {key}"}, timeout=timeout)
        choices = resp.get("choices") if isinstance(resp, dict) else None
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            msg = choices[0].get("message")
            return (str(msg.get("content") or "") if isinstance(msg, dict) else ""), None
        return "", None
    if provider == "claude":
        payload = {
            "model": model,
            "max_tokens": 1024,
            "system": system_prompt,
            "messages": [{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}},
                {"type": "text", "text": user_prompt},
            ]}],
        }
        resp = _http_json("https://api.anthropic.com/v1/messages", method="POST", payload=payload,
                          headers={"x-api-key": key, "anthropic-version": "2023-06-01"}, timeout=timeout)
        parts = [str(b.get("text") or "") for b in (resp.get("content") or []) if isinstance(b, dict) and b.get("type") == "text"]
        return "\n".join(parts), None
    if provider == "gemini":
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [
                {"text": user_prompt},
                {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
            ]}],
            "generationConfig": {"temperature": 0.2},
        }
        url = ("https://generativelanguage.googleapis.com/v1beta/models/"
               f"{urllib.parse.quote(model, safe='')}:generateContent")
        resp = _http_json(url, method="POST", payload=payload, headers={"x-goog-api-key": key}, timeout=timeout)
        cands = resp.get("candidates") if isinstance(resp, dict) else []
        parts_out: List[str] = []
        if isinstance(cands, list) and cands and isinstance(cands[0], dict):
            content = cands[0].get("content") or {}
            for part in (content.get("parts") or []) if isinstance(content, dict) else []:
                if isinstance(part, dict) and "text" in part:
                    parts_out.append(str(part["text"]))
        return "\n".join(parts_out), None
    raise ValueError(f"Unknown provider {provider!r}.")


def analyze_2d_extrude(
    image: Any,
    config: Optional[Dict[str, Any]] = None,
    goal: str = DEFAULT_EXTRUDE2D_GOAL,
    timeout: int = DEFAULT_TIMEOUT_S,
) -> Extrude2DRecommendation:
    """Recommend 2D Extrude settings using the Setup tab's provider (offline always works)."""
    if image is None:
        raise ValueError("Upload a 2D image, logo, or PNG first.")
    cfg = _sanitize_config(config if config is not None else load_config())
    provider = cfg["provider"]
    goal = goal if goal in EXTRUDE2D_GOALS else DEFAULT_EXTRUDE2D_GOAL
    if provider == "offline" or provider not in PROVIDERS:
        return analyze_2d_offline(image, goal=goal)
    model = strip_model_label(cfg["models"].get(provider, "")) or DEFAULT_MODELS.get(provider, "")
    pil = _prepare_pil_images([image], max_images=1)[0]
    try:
        text, unloaded = _call_2d_provider(provider, cfg, model, pil, goal, timeout)
    except ValueError:
        raise
    except RuntimeError as exc:
        fb = analyze_2d_offline(image, goal=goal)
        fb.summary = (
            f"{PROVIDERS[provider]} unavailable ({redact_secrets(str(exc))}); used built-in offline rules. "
            + fb.summary
        )
        return fb
    return _parse_2d_json(text, image, provider, model, goal, vram_unloaded=unloaded)


def format_2d_recommendation_md(rec: Extrude2DRecommendation, applied: bool = False) -> str:
    s = rec.settings or {}
    lines = [
        f"**Detected:** {rec.image_type.replace('_', ' ')}  |  **Source:** {rec.source}",
        "",
        rec.summary,
        "",
        "**Recommended 2D settings:**",
        f"- **Mode:** `{s.get('mode')}`",
        f"- **Mask:** `{s.get('mask_source')}`, threshold {s.get('mask_threshold')}, "
        f"smoothing {float(s.get('mask_smooth_px', 0)):.1f} px (higher = softer), "
        f"speckle min area {float(s.get('min_speckle_mm2', 0)):.2f} mm² (higher = more removed)",
        f"- **Simplify:** {float(s.get('simplify_mm', 0)):.2f} mm (lower = finer detail)",
    ]
    if s.get("mode") == "multilayer":
        hd = s.get("height_direction", "dark_raised")
        hd_txt = "darker tones stand higher" if hd == "dark_raised" else "lighter tones stand higher"
        lines.append(
            f"- **Height tiers:** {s.get('num_layers')} (higher = more tiers), step "
            f"{float(s.get('layer_step_mm', 1)):.2f} mm, base {float(s.get('base_thickness_mm', 5)):.2f} mm"
        )
        lines.append(f"- **Height direction:** `{hd}` ({hd_txt})")
    if s.get("mode") == "inlay":
        lines.append(f"- **Clearance:** {float(s.get('clearance_mm', 0.2)):.2f} mm (female +half outward, male -half inward)")
    if s.get("mode") != "inlay":
        if s.get("backing_enabled"):
            lines.append(
                f"- **Backing plate:** On — {float(s.get('backing_thickness_mm', 0)):.2f} mm thick, "
                f"{float(s.get('backing_margin_mm', 2)):.2f} mm margin"
            )
        else:
            lines.append("- **Backing plate:** Off")
    if rec.warnings:
        lines.append("")
        lines.append("**Warnings:**")
        lines.extend(f"- ⚠️ {w}" for w in rec.warnings)
    if rec.tips:
        lines.append("")
        lines.append("**Tips:**")
        lines.extend(f"- {t}" for t in rec.tips)
    if applied:
        lines.append("")
        lines.append("✅ **Applied recommended 2D settings to the controls below.**")
    return redact_secrets("\n".join(lines))
