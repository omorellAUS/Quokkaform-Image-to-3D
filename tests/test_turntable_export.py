"""Turntable video export: options, background colour, render modes, GIF, history (fake renderer)."""
import os

import numpy as np
import pytest

from app.backend import history, jobs, model, settings_store as ss
from tests.fakes import trellis_fake


def test_check_options_and_colours():
    o = model.check_video_options()
    assert o == dict(resolution=512, bg=(0, 0, 0), mode="both", gif=False)
    assert model.check_video_options(768, "#ffffff", "color", True)["mode"] == "colour"
    assert model.check_video_options(256, "rgba(10, 20, 30, 1)")["bg"] == (10, 20, 30)
    for bad in (dict(resolution=500), dict(mode="wire"), dict(bg="#zzz")):
        with pytest.raises(ValueError):
            model.check_video_options(**bad)
    assert ss.validate({"video_bg": "#ABC"})["video_bg"] == "#aabbcc"
    assert ss.validate({"video_bg": "nope"})["video_bg"] == "#000000"


def test_plan_respects_resolution():
    assert model.video_plan(None, True, 12, 1024)["resolution"] == 1024
    assert model.video_plan(int(1.5 * 1024 ** 3), True, 12, 1024)["resolution"] == 384
    assert model.video_plan(int(1.5 * 1024 ** 3), True, 12, 256)["resolution"] == 256
    assert model.video_plan(None, True, 12)["resolution"] == model.VIDEO_RESOLUTION


def test_composite_bg():
    f = np.zeros((4, 4, 3), np.uint8)
    f[1, 1] = (10, 20, 30)
    out = model.composite_bg(f, (255, 0, 0))
    assert tuple(out[0, 0]) == (255, 0, 0) and tuple(out[1, 1]) == (10, 20, 30)
    assert model.composite_bg(f, (0, 0, 0)) is f


@pytest.mark.parametrize("mode,kinds,width", [("both", {"normal", "color"}, 2 * 256), ("colour", {"color"}, 256),
                                              ("normal", {"normal"}, 256)])
def test_render_modes_bg_and_gif(monkeypatch, tmp_path, mode, kinds, width):
    import imageio.v2 as iio

    trellis_fake.install(monkeypatch)
    path = str(tmp_path / "turntable.mp4")
    opts = model.check_video_options(256, "#ffffff", mode, True)
    ok = model.render_turntable(trellis_fake.FakeMesh(), trellis_fake.FakeGaussian(), path, notes=[], seconds=6,
                                options=opts)
    assert ok and os.path.isfile(path) and os.path.isfile(str(tmp_path / "turntable.gif"))
    assert {c["kind"] for c in trellis_fake.RENDER_CALLS} == kinds
    assert all(c["resolution"] == 256 for c in trellis_fake.RENDER_CALLS)
    for c in trellis_fake.RENDER_CALLS:
        if c["kind"] == "color":
            assert c["bg"] == (1.0, 1.0, 1.0)            # Gaussian renderer gets the colour (0-1)
    first = iio.get_reader(path).get_next_data()
    assert first.shape[1] == width and first[2, 2].min() > 200   # white background, also on normals
    from PIL import Image

    with Image.open(tmp_path / "turntable.gif") as g:
        assert g.n_frames >= 30 and max(g.size) <= model.GIF_MAX_SIDE


def test_colour_without_gaussians_falls_back(monkeypatch, tmp_path):
    trellis_fake.install(monkeypatch)
    notes = []
    ok = model.render_turntable(trellis_fake.FakeMesh(), None, str(tmp_path / "t.mp4"), notes=notes, seconds=4,
                                options=model.check_video_options(256, mode="colour"))
    assert ok and {c["kind"] for c in trellis_fake.RENDER_CALLS} == {"normal"} and "normals rendered" in notes[0]


def test_settings_to_job_and_history(tmp_path):
    s = {**ss.DEFAULTS, "video_resolution": 768, "video_bg": "#112233", "video_mode": "normal", "video_gif": True}
    assert jobs.generation_kwargs(s)["video_options"] == dict(resolution=768, bg=(17, 34, 51), mode="normal", gif=True)
    src = tmp_path / "v"
    src.mkdir()
    (src / "turntable.mp4").write_bytes(b"mp4")
    (src / "turntable.gif").write_bytes(b"gif")
    run = history.Run(tmp_path / "out", "x")
    run.add_video(str(src / "turntable.mp4"))
    assert run.meta["files"]["video_gif"] == "turntable.gif" and (run.folder / "turntable.gif").is_file()
    run.finish("ok", {})
    loaded = history.load_run(str(run.folder))
    assert loaded["paths"]["video_gif"].endswith("turntable.gif")
