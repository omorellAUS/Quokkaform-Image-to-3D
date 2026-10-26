"""app.backend.paths: per-user folders and model cache variables (old caches reused)."""
from pathlib import Path

from app.backend import paths


def _win_env(tmp_path, **extra):
    env = {"LOCALAPPDATA": str(tmp_path / "Local"), "USERPROFILE": str(tmp_path / "user")}
    env.update(extra)
    return env


def _touch(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")


def test_windows_folders(tmp_path):
    env = _win_env(tmp_path)
    base = tmp_path / "Local" / "QuokkaForm"
    assert paths.data_dir(env, "win32") == base
    assert paths.models_dir(env, "win32") == base / "models"
    assert paths.logs_dir(env, "win32") == base / "logs"
    assert paths.runtime_dir(env, "win32") == base / "runtime"
    assert paths.webview_dir(env, "win32") == base / "webview"


def test_data_dir_override_and_linux(tmp_path):
    assert paths.data_dir({"IMG3D_DATA_DIR": str(tmp_path / "d")}, "win32") == tmp_path / "d"
    assert paths.data_dir({"HOME": str(tmp_path)}, "linux") == tmp_path / ".local" / "share" / "quokkaform"
    assert paths.data_dir({"HOME": str(tmp_path), "XDG_DATA_HOME": str(tmp_path / "x")}, "linux") == tmp_path / "x" / "quokkaform"


def test_fresh_windows_uses_models_folder(tmp_path):
    env = _win_env(tmp_path)
    models = tmp_path / "Local" / "QuokkaForm" / "models"
    assert paths.model_env(env, "win32") == {
        "HF_HOME": str(models / "huggingface"),
        "TORCH_HOME": str(models / "torch"),
        "U2NET_HOME": str(models / "u2net"),
    }


def test_old_caches_are_reused(tmp_path):
    env = _win_env(tmp_path)
    user = tmp_path / "user"
    (user / ".cache" / "huggingface" / "hub" / "models--microsoft--TRELLIS-image-large").mkdir(parents=True)
    _touch(user / ".cache" / "torch" / "hub" / "checkpoints" / "dinov2_vitl14_reg4_pretrain.pth")
    _touch(user / ".u2net" / "birefnet-general-lite.onnx")
    out = paths.model_env(env, "win32")
    models = tmp_path / "Local" / "QuokkaForm" / "models"
    assert out["HF_HOME"] == str(models / "huggingface")          # token etc. in the new place
    assert out["HF_HUB_CACHE"] == str(user / ".cache" / "huggingface" / "hub")
    assert out["TORCH_HOME"] == str(user / ".cache" / "torch")
    assert out["U2NET_HOME"] == str(user / ".u2net")


def test_new_folder_wins_when_it_has_as_many_models(tmp_path):
    env = _win_env(tmp_path)
    user = tmp_path / "user"
    models = tmp_path / "Local" / "QuokkaForm" / "models"
    _touch(user / ".u2net" / "birefnet-general-lite.onnx")
    _touch(models / "u2net" / "birefnet-general-lite.onnx")
    (models / "huggingface" / "hub" / "models--microsoft--TRELLIS-image-large").mkdir(parents=True)
    (user / ".cache" / "huggingface" / "hub" / "models--microsoft--TRELLIS-image-large").mkdir(parents=True)
    out = paths.model_env(env, "win32")
    assert out["U2NET_HOME"] == str(models / "u2net")
    assert "HF_HUB_CACHE" not in out


def test_user_variables_are_kept(tmp_path):
    env = _win_env(tmp_path, HF_HOME="D:/hf", TORCH_HOME="D:/torch", U2NET_HOME="D:/u2")
    assert paths.model_env(env, "win32") == {}
    env = _win_env(tmp_path, HF_HUB_CACHE="D:/hub")
    assert "HF_HOME" not in paths.model_env(env, "win32")


def test_linux_untouched_unless_data_dir_set(tmp_path):
    assert paths.model_env({"HOME": str(tmp_path)}, "linux") == {}
    out = paths.model_env({"HOME": str(tmp_path), "IMG3D_DATA_DIR": str(tmp_path / "d")}, "linux")
    assert out["TORCH_HOME"] == str(tmp_path / "d" / "models" / "torch")


def test_apply_env_is_idempotent(tmp_path):
    env = _win_env(tmp_path)
    first = paths.apply_env(env, "win32")
    assert env["TORCH_HOME"] == first["TORCH_HOME"]
    assert paths.apply_env(env, "win32") == {}


def test_app_root_contains_app():
    assert (paths.app_root() / "app" / "backend" / "paths.py").is_file()


def test_main_applies_env_before_gradio_import():
    src = (paths.app_root() / "app" / "main.py").read_text(encoding="utf-8")
    assert src.index("paths.apply_env()") < src.index("import gradio")
    src = (paths.app_root() / "app" / "download_models.py").read_text(encoding="utf-8")
    assert "paths.apply_env()" in src


def test_message_wording_dev_vs_installed(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "app_root", lambda: tmp_path)
    monkeypatch.setenv("IMG3D_DATA_DIR", str(tmp_path / "data"))
    assert not paths.is_dev_checkout()
    assert "QuokkaForm Setup (repair)" in paths.repair_command()
    assert "QuokkaForm Setup (repair)" in paths.download_command()
    assert str(tmp_path / "data" / "logs") in paths.details_hint()
    (tmp_path / "start.bat").write_text("@echo off")
    assert paths.is_dev_checkout()
    assert paths.repair_command() == "'start.bat --reinstall'"
    assert paths.download_command() == "'start.bat --download-models'"
    assert paths.details_hint() == "Details are in the console window."
