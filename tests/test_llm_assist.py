"""Tests for the AI Settings Assistant (LLM) backend and UI wiring."""

from __future__ import annotations

import io
import json
import os
import sys
from unittest.mock import patch

import gradio as gr
import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.backend import llm_assist, settings_store


# ---- Synthetic test images ----

def _mechanical_image() -> Image.Image:
    """Crisp axis-aligned geometric bracket with flat panels on a clean light backdrop."""
    im = Image.new("RGB", (256, 256), (242, 242, 242))
    draw = ImageDraw.Draw(im)
    draw.rectangle([44, 44, 212, 212], fill=(90, 100, 115), outline=(20, 20, 20), width=4)
    draw.rectangle([76, 76, 180, 140], fill=(165, 175, 185), outline=(25, 25, 25), width=3)
    draw.rectangle([92, 152, 164, 196], fill=(55, 65, 75), outline=(15, 15, 15), width=3)
    return im


def _organic_image() -> Image.Image:
    """Smooth radial shaded organic blob with curved gradients and no hard straight edges."""
    y, x = np.mgrid[0:256, 0:256].astype(np.float32)
    cx, cy = 128.0, 128.0
    dx = (x - cx) / 72.0
    dy = (y - cy) / 84.0
    angle = np.arctan2(dy, dx)
    wobble = 1.0 + 0.14 * np.sin(3.0 * angle) + 0.08 * np.cos(5.0 * angle)
    r = np.hypot(dx, dy) / wobble
    shade = np.clip(1.0 - 0.55 * r, 0.0, 1.0)
    # Soft feathered mask so edges are smooth and curved
    alpha = np.clip((1.05 - r) * 3.0, 0.0, 1.0)
    bg = np.full((256, 256, 3), 235.0, dtype=np.float32)
    obj = np.stack(
        [
            80.0 + 130.0 * shade + 18.0 * np.sin(x * 0.05) * np.cos(y * 0.05),
            65.0 + 110.0 * shade,
            55.0 + 95.0 * shade,
        ],
        axis=-1,
    )
    comp = bg * (1.0 - alpha[:, :, None]) + obj * alpha[:, :, None]
    return Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8), mode="RGB")


def _dark_cluttered_image() -> Image.Image:
    """Dark low-contrast image with a busy noisy border."""
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 240, size=(192, 192, 3), dtype=np.uint8)
    arr[40:152, 40:152] = rng.integers(10, 45, size=(112, 112, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


class _FakeHTTPResponse:
    def __init__(self, payload: dict):
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


# ---- 1. Offline analyzer tests ----

def test_offline_mechanical_vs_organic():
    mech = llm_assist.analyze_offline([_mechanical_image()], goal="freeform_cad")
    org = llm_assist.analyze_offline([_organic_image()], goal="freeform_cad")

    assert mech.subject_type == "mechanical"
    assert mech.settings["hard_surface"] is True
    assert mech.settings["hard_surface_strength"] >= 0.5
    assert mech.settings["export_quads"] is True
    assert mech.settings["quad_align"] is True
    assert 200 <= mech.settings["quad_faces"] <= 30000
    assert any("SolidCraft" in t or "Fusion 360" in t for t in mech.tips)

    assert org.subject_type == "organic"
    assert org.settings["hard_surface"] is False
    assert org.settings["hard_surface_strength"] == 0.0
    assert org.settings["export_quads"] is True
    assert org.settings["quad_faces"] >= mech.settings["quad_faces"]


def test_offline_dark_cluttered_and_multi_image_and_goals():
    rec = llm_assist.analyze_offline([_dark_cluttered_image(), _mechanical_image()], goal="print_3d")
    assert rec.settings["cleanup"] is True
    assert rec.settings["bg_model"] == "birefnet-general"
    assert rec.settings["multi_image_mode"] == "multidiffusion"
    assert rec.settings["export_quads"] is False
    assert rec.settings["simplify"] <= 0.88


# ---- 2. JSON extraction & safe clamping tests ----

def test_json_extraction_and_clamping():
    raw_reply = (
        "Here are my recommended settings:\n"
        "```json\n"
        '{\n'
        '  "subject_type": "mechanical",\n'
        '  "summary": "Crisp mechanical bracket.",\n'
        '  "tips": ["Check scale in mm.", "Import quad OBJ into SolidCraft."],\n'
        '  "settings": {\n'
        '    "hard_surface": "yes",\n'
        '    "hard_surface_strength": 9.5,\n'
        '    "export_quads": true,\n'
        '    "quad_faces": 500000,\n'
        '    "quad_align": true,\n'
        '    "quad_feature_angle": -10,\n'
        '    "simplify": 0.1,\n'
        '    "ss_steps": 999,\n'
        '    "slat_steps": 0,\n'
        '    "bg_model": "nonexistent-model",\n'
        '    "cleanup": "false"\n'
        '  }\n'
        '}\n'
        "```\n"
        "Hope that helps!"
    )
    rec = llm_assist.parse_recommendation_json(raw_reply, provider_used="Test", goal="freeform_cad", num_images=1)
    s = rec.settings
    assert rec.subject_type == "mechanical"
    assert s["hard_surface"] is True
    assert s["hard_surface_strength"] == 1.0
    assert s["quad_faces"] == 100000
    assert s["quad_align"] is False  # forced off above 30,000 quads
    assert s["quad_feature_angle"] == 5.0
    assert s["simplify"] == 0.5
    assert s["ss_steps"] == 50
    assert s["slat_steps"] == 1
    assert s["bg_model"] == settings_store.DEFAULTS["bg_model"]
    assert s["cleanup"] is False
    assert "multi_image_mode" not in s


def test_clamping_missing_keys_and_invalid_types():
    rec = llm_assist.parse_recommendation_json(
        '{"subject_type": "unknown", "settings": {"quad_faces": "not-a-number", "hard_surface": false, "hard_surface_strength": 0.9}}',
        provider_used="Test",
        goal="freeform_cad",
    )
    assert rec.subject_type == "mixed"
    assert rec.settings["hard_surface"] is False
    assert rec.settings["hard_surface_strength"] == 0.0
    assert 200 <= rec.settings["quad_faces"] <= 100000


# ---- 3. Ollama vision-model detection ----

def test_ollama_vision_detection():
    assert llm_assist.is_ollama_vision_model("qwen3.5:4b") is True
    assert llm_assist.is_ollama_vision_model("qwen2.5vl:7b") is True
    assert llm_assist.is_ollama_vision_model("gemma4:12b") is True
    assert llm_assist.is_ollama_vision_model("llava:latest") is True
    assert llm_assist.is_ollama_vision_model("qwen3:8b") is False
    assert llm_assist.is_ollama_vision_model("qwen3:14b") is False
    assert llm_assist.is_ollama_vision_model("qwen2.5-coder:14b") is False
    assert llm_assist.is_ollama_vision_model("custom-model:latest", {"capabilities": ["completion", "vision"]}) is True
    assert llm_assist.is_ollama_vision_model("custom-model:latest", {"capabilities": ["completion"]}) is False


def test_list_ollama_models_labels_and_sorts():
    def fake_urlopen(req, timeout=10):
        url = req.full_url
        if url.endswith("/api/tags"):
            return _FakeHTTPResponse(
                {
                    "models": [
                        {"name": "qwen3:8b"},
                        {"name": "qwen2.5-coder:14b"},
                        {"name": "qwen3.5:4b"},
                    ]
                }
            )
        if url.endswith("/api/show"):
            body = json.loads(req.data.decode("utf-8"))
            if body["name"] == "qwen3.5:4b":
                return _FakeHTTPResponse({"capabilities": ["completion", "vision"]})
            return _FakeHTTPResponse({"capabilities": ["completion"]})
        raise AssertionError(f"Unexpected URL: {url}")

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        models = llm_assist.list_ollama_models("http://localhost:11434")

    assert models[0]["name"] == "qwen3.5:4b"
    assert models[0]["vision"] is True
    assert models[0]["label"] == "qwen3.5:4b [vision]"
    text_only = {m["name"]: m for m in models[1:]}
    assert text_only["qwen3:8b"]["vision"] is False
    assert text_only["qwen3:8b"]["label"] == "qwen3:8b [text-only]"
    assert text_only["qwen2.5-coder:14b"]["vision"] is False


# ---- 4. Provider payload shapes & parsing ----

_SAMPLE_LLM_JSON = json.dumps(
    {
        "subject_type": "mechanical",
        "summary": "Hard-edged mechanical housing.",
        "tips": ["Great candidate for SolidCraft freeform quad editing."],
        "settings": {
            "hard_surface": True,
            "hard_surface_strength": 0.75,
            "export_quads": True,
            "quad_faces": 10000,
            "quad_align": True,
            "quad_feature_angle": 28,
            "quad_group_flat": True,
            "quad_adaptive": True,
            "simplify": 0.92,
            "ss_steps": 35,
            "slat_steps": 35,
            "bg_model": "birefnet-general-lite",
            "cleanup": False,
        },
    }
)


def test_ollama_payload_includes_keep_alive_zero():
    captured = {}

    def fake_urlopen(req, timeout=60):
        captured["url"] = req.full_url
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _FakeHTTPResponse({"message": {"content": _SAMPLE_LLM_JSON}})

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        rec = llm_assist.analyze_with_ollama(
            [_mechanical_image()],
            model="qwen3.5:4b [vision]",
            base_url="http://localhost:11434/",
            goal="freeform_cad",
        )

    assert captured["url"] == "http://localhost:11434/api/chat"
    assert captured["body"]["keep_alive"] == 0
    assert captured["body"]["stream"] is False
    assert captured["body"]["model"] == "qwen3.5:4b"
    assert len(captured["body"]["messages"][1]["images"]) == 1
    assert "SolidCraft" in captured["body"]["messages"][1]["content"]
    assert rec.settings["quad_faces"] == 10000


@pytest.mark.parametrize(
    "provider,expected_url",
    [
        ("grok", "https://api.x.ai/v1/chat/completions"),
        ("openai", "https://api.openai.com/v1/chat/completions"),
    ],
)
def test_grok_and_openai_payloads(provider, expected_url):
    captured = {}

    def fake_urlopen(req, timeout=60):
        captured["url"] = req.full_url
        captured["headers"] = {k.lower(): v for k, v in req.header_items()}
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _FakeHTTPResponse({"choices": [{"message": {"content": _SAMPLE_LLM_JSON}}]})

    cfg = llm_assist.default_config()
    cfg["provider"] = provider
    cfg["api_keys"][provider] = "sk-secret-test-key-999"

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        rec = llm_assist.analyze_images([_mechanical_image()], config=cfg, goal="freeform_cad")

    assert captured["url"] == expected_url
    assert captured["headers"]["authorization"] == "Bearer sk-secret-test-key-999"
    user_blocks = captured["body"]["messages"][1]["content"]
    assert any(b.get("type") == "image_url" for b in user_blocks)
    md = llm_assist.format_recommendation_md(rec, applied=True)
    assert "sk-secret-test-key-999" not in md


def test_claude_payload_and_headers():
    captured = {}

    def fake_urlopen(req, timeout=60):
        captured["url"] = req.full_url
        captured["headers"] = {k.lower(): v for k, v in req.header_items()}
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _FakeHTTPResponse({"content": [{"type": "text", "text": _SAMPLE_LLM_JSON}]})

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        rec = llm_assist.analyze_with_claude([_mechanical_image()], api_key="sk-ant-secret", goal="freeform_cad")

    assert captured["url"] == "https://api.anthropic.com/v1/messages"
    assert captured["headers"]["x-api-key"] == "sk-ant-secret"
    assert captured["headers"]["anthropic-version"] == "2023-06-01"
    blocks = captured["body"]["messages"][0]["content"]
    assert blocks[0]["type"] == "image"
    assert blocks[0]["source"]["type"] == "base64"
    assert rec.subject_type == "mechanical"


def test_gemini_payload_and_headers():
    captured = {}

    def fake_urlopen(req, timeout=60):
        captured["url"] = req.full_url
        captured["headers"] = {k.lower(): v for k, v in req.header_items()}
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _FakeHTTPResponse(
            {"candidates": [{"content": {"parts": [{"text": _SAMPLE_LLM_JSON}]}}]}
        )

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        rec = llm_assist.analyze_with_gemini([_mechanical_image()], api_key="AIza-secret", goal="freeform_cad")

    assert "generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent" in captured["url"]
    assert captured["headers"]["x-goog-api-key"] == "AIza-secret"
    parts = captured["body"]["contents"][0]["parts"]
    assert any("inline_data" in p for p in parts)
    assert rec.settings["export_quads"] is True


# ---- 5. Settings persistence & secret hygiene ----

def test_config_roundtrip_preserves_settings_and_hides_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("IMG3D_CONFIG_DIR", str(tmp_path))

    # Save generation settings first
    settings_store.save({**settings_store.DEFAULTS, "quad_faces": 12345})

    cfg = llm_assist.default_config()
    cfg["provider"] = "grok"
    cfg["ollama_url"] = "http://127.0.0.1:11434"
    cfg["models"]["grok"] = "grok-2-vision-latest"
    cfg["api_keys"]["grok"] = "xai-super-secret-token"
    saved = llm_assist.save_config(cfg)
    assert saved is not None

    # Saving regular generation settings again must NOT wipe llm_assist config
    settings_store.save({**settings_store.DEFAULTS, "quad_faces": 9000})
    loaded_settings = settings_store.load()
    loaded_llm = llm_assist.load_config()
    assert loaded_settings["quad_faces"] == 9000
    assert loaded_llm["provider"] == "grok"
    assert loaded_llm["api_keys"]["grok"] == "xai-super-secret-token"

    # test_connection must never echo the API key in its status message
    with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse({"data": []})):
        ok, msg = llm_assist.test_connection(loaded_llm)
    assert ok is True
    assert "xai-super-secret-token" not in msg


# ---- 6. Gradio UI wiring sanity check ----

def test_gradio_ui_wiring_scan_and_apply(tmp_path, monkeypatch):
    monkeypatch.setenv("IMG3D_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("IMG3D_OUTPUT_DIR", str(tmp_path / "out"))
    sys.argv = ["pytest"]
    from app import main as m

    assert isinstance(m.demo, gr.Blocks)
    api = m.demo.get_api_info()["named_endpoints"]
    for ep in ("/llm_scan", "/llm_apply", "/llm_save", "/llm_test", "/llm_refresh_ollama"):
        assert ep in api

    rec_dict, md, apply_upd = m.llm_scan_photo(
        "single", _mechanical_image(), None, None, None,
        "freeform_cad", "offline", llm_assist.DEFAULT_OLLAMA_URL, "qwen3.5:4b", "", "",
    )
    assert isinstance(rec_dict, dict)
    assert rec_dict["subject_type"] == "mechanical"
    assert apply_upd["interactive"] is True
    assert "Freeform CAD edit" in md

    applied = m.llm_apply_recommendation(rec_dict)
    assert len(applied) == len(llm_assist.APPLY_KEYS) + 1
    assert "Applied recommended settings" in applied[-1]
    key_idx = {k: i for i, k in enumerate(llm_assist.APPLY_KEYS)}
    assert applied[key_idx["hard_surface"]] is True
    assert applied[key_idx["export_quads"]] is True
    assert applied[key_idx["quad_align"]] is True
