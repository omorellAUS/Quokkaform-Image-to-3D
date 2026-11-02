"""The Expert UI builds without a GPU (no TRELLIS weights) and its new callbacks work."""
import os
import sys

import gradio as gr
import pytest

from tests.test_video_frames import _walkaround, _write_clip


@pytest.fixture(scope="module")
def main(tmp_path_factory):
    d = tmp_path_factory.mktemp("ui")
    os.environ.setdefault("IMG3D_CONFIG_DIR", str(d / "cfg"))
    os.environ.setdefault("IMG3D_OUTPUT_DIR", str(d / "out"))
    sys.argv = ["x"]
    from app import main as m

    return m


def test_ui_builds(main):
    assert isinstance(main.demo, gr.Blocks)
    for k in ("scale_mode", "turntable_mm", "known_height_mm", "quality_preset"):
        assert k in main.SETTING_KEYS
    api = main.demo.get_api_info()["named_endpoints"]
    assert "/video_extract" in api


def test_video_extract_and_collect(main, tmp_path):
    frames, _ = _walkaround(100)
    clip = tmp_path / "w.mp4"
    _write_clip(clip, frames)
    state, gallery, pick, note = main.video_extract(str(clip), "high")
    assert len(state["frames"]) == 8 and len(gallery) == 8 and pick["value"] == state["labels"]
    keep = state["labels"][:5]
    imgs = main._collect_images("video", None, None, state, keep)
    assert len(imgs) == 5
    assert len(main.video_show_picked(state, keep)) == 5
    with pytest.raises(gr.Error):
        main._collect_images("video", None, None, state, [])
    with pytest.raises(gr.Error):
        main._collect_images("video", None, None, None, None)
    with pytest.raises(gr.Error):
        main.video_extract(None)


def test_scale_markdown(main):
    md = main._scale_md({"scale_text": "Scale: Height = 100 mm (measured)\nReal-world size: width 1.0 x depth 2.0 x height 100.0 mm"})
    assert md.startswith("**Real-world size") and "- Scale: Height = 100 mm" in md
    assert main._scale_md({}) == ""
