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


def test_batch_ui_queue_and_api(main, tmp_path):
    from tests.test_batch_expert import make_folder

    api = main.demo.get_api_info()["named_endpoints"]
    assert "/batch_queue" in api
    names = [p["parameter_name"] for p in api["/batch_run"]["parameters"]]
    assert names[:3] == ["files", "folder", "recursive"] and names[-2:] == ["subfolders", "jobs_table"]
    assert "quad_faces" in names and "cleanup" in names
    d = make_folder(tmp_path)
    table, msg = main.batch_queue(None, str(d), False, True)
    assert [r[1] for r in table] == ["single.png", "walk.mp4", "boot", "cup"] and "1 multi-image" in msg
    with pytest.raises(gr.Error):
        main.batch_queue(None, str(tmp_path / "nope"), False, False)
    md = main._rows_md([[1, "boot", "done", 3.2, "/x/2026_boot", "", "5 photos", "10.0 x 20.0 x 200.0", "200 mm height"]])
    assert "| 1 | boot | 5 photos | ✅ done | 3.2 | 10.0 x 20.0 x 200.0 | 200 mm height | 2026_boot |  |" in md
    assert main.batch_status()[3] is None or os.path.isfile(main.batch_status()[3])
