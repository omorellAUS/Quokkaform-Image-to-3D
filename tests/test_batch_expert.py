"""Batch polish: subfolder = one object, videos, per-job settings, continue-on-error, CSV report."""
import csv
import json
import os

import numpy as np
import pytest
from PIL import Image

from app.backend import batch, settings_store as ss
from tests.fakes import trellis_fake
from tests.fakes.scenes import textured


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("IMG3D_OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("IMG3D_CONFIG_DIR", str(tmp_path / "cfg"))
    batch._active = None
    trellis_fake.install(monkeypatch)
    monkeypatch.setattr(batch.selection, "release", lambda: None)
    monkeypatch.setattr(batch.background, "release_session", lambda: None)
    return tmp_path


def settings(**kw):
    return dict(ss.DEFAULTS, remove_bg=False, texture_mode="none", render_video=False, auto_select=False,
                formats=["stl"], **kw)


def _png(path, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(textured(seed, H=160, W=160)).save(path)


def _clip(path, n=40):
    import imageio.v2 as iio

    base = np.concatenate([textured(s, H=160, W=160) for s in range(4)], axis=1)
    w = iio.get_writer(str(path), fps=10, codec="libx264", quality=9, macro_block_size=1)
    for i in range(n):
        x = int(i * (base.shape[1] - 160) / n)
        w.append_data(np.ascontiguousarray(base[:, x:x + 160]))
    w.close()


def make_folder(root):
    d = root / "photos"
    _png(d / "single.png", 1)
    for i in range(4):
        _png(d / "boot" / f"v{i}.png", 10 + i)
    _png(d / "boot" / "more" / "v9.png", 20)       # deeper photos belong to the same object
    _png(d / "cup" / "only.png", 30)
    _clip(d / "walk.mp4")
    (d / "empty").mkdir()
    return d


def test_collect_jobs_subfolders_are_objects(env):
    d = make_folder(env)
    jobs, notes = batch.collect_jobs([], str(d), subfolder_objects=True)
    by = {j["name"]: j for j in jobs}
    assert set(by) == {"single.png", "walk.mp4", "boot", "cup"} and not notes
    assert by["boot"]["kind"] == "multi" and len(by["boot"]["paths"]) == 5
    assert by["cup"]["kind"] == "image" and by["walk.mp4"]["kind"] == "video"
    flat, _ = batch.collect_jobs([], str(d), recursive=True)        # off: one model per file
    assert len(flat) == 8 and all(len(j["paths"]) == 1 for j in flat)
    table = batch.job_table(jobs)
    assert [r[1] for r in table] == [j["name"] for j in jobs] and len(table[0]) == len(batch.JOB_COLUMNS)


def test_parse_row():
    row = [1, "boot", 5, "Turntable", "", "", "300", "150", "High", "yes", "1000"]
    assert batch.parse_row(row) == dict(scale_mode="turntable", turntable_mm=300.0, known_height_mm=150.0,
                                        quality_preset="high", cleanup=True, export_quads=True, quad_faces=1000)
    assert batch.parse_row([2, "a", 1, "", "120", "height", "", "", "", "no", "0"]) == dict(
        target_size_mm=120.0, size_axis="z", cleanup=False, export_quads=False)
    assert batch.parse_row([3, "a", 1, "", "", "", "", "", "", "", "50"])["quad_faces"] == 200   # clamped
    assert batch.parse_row([4, "a", 1] + [""] * 8) == {}
    assert batch.parse_row([5, "a", 1, float("nan")] + [None] * 7) == {}                       # pandas blanks
    for bad in ([6, "a", 1, "laser"], [7, "a", 1, "", "big"], [8, "a", 1, "", "", "up"],
                [9, "a", 1, "", "", "", "", "", "ultra"], [10, "a", 1, "", "", "", "", "", "", "maybe"]):
        with pytest.raises(ValueError):
            batch.parse_row(bad)
    t = batch.parse_table({"headers": batch.JOB_COLUMNS, "data": [[1, "x", 1, "laser"], [2, "y", 1, "", "80"]]})
    assert t["x"].startswith("per-job settings:") and t["y"] == {"target_size_mm": 80.0}


def test_batch_per_job_settings_errors_and_report(env):
    d = make_folder(env)
    jobs, _ = batch.collect_jobs([], str(d), subfolder_objects=True)
    table = batch.job_table(jobs)
    rows = {r[1]: r for r in table}
    rows["boot"][3:11] = ["", "200", "height", "", "", "high", "no", "1000"]   # multi-image, 200 mm tall, quads
    rows["single.png"][3:11] = ["", "50", "width", "", "", "draft", "", ""]
    rows["cup"][3] = "laser"                                                  # bad row: only this job fails
    rows["walk.mp4"][3:11] = ["turntable", "", "", "300", "", "", "", ""]     # no disc in the clip -> fails fast
    b = batch.Batch(jobs, settings(target_size_mm=0), log=lambda *a: None, overrides=batch.parse_table(table))
    b.run()
    st = {it["name"]: it for it in b.items}
    assert {k: v["status"] for k, v in st.items()} == {"single.png": "done", "boot": "done", "cup": "failed",
                                                        "walk.mp4": "failed"}
    assert st["cup"]["message"].startswith("Generation stopped before TRELLIS ran: per-job settings") and "laser" in st["cup"]["message"]
    assert "turntable" in st["walk.mp4"]["message"].lower() and "before TRELLIS" in st["walk.mp4"]["message"]
    boot = st["boot"]
    assert boot["size_mm"][2] == pytest.approx(200, rel=0.01) and boot["scale"] == "200 mm height"
    assert boot["quad_ratio"] >= 0.95 and "model_quads.obj" in os.listdir(boot["folder"])
    meta = json.load(open(os.path.join(boot["folder"], "settings.json")))
    assert meta["kind"] == "batch" and len(meta["inputs"]) >= 4 and meta["views"]["of"] == 5   # High: 4-8 of 5
    assert st["single.png"]["size_mm"][0] == pytest.approx(50, rel=0.01)
    # summary on screen
    s = b.summary()
    assert "Batch finished" in s and "2 done" in s and "2 failed" in s
    assert "**Succeeded:**" in s and "boot" in s and "**Failed:**" in s and "- cup: Generation stopped before TRELLIS ran: per-job settings" in s
    # CSV report in the outputs folder (not listed as a run)
    assert b.report_path and os.path.dirname(b.report_path) == str(env / "out" / "batch_reports")
    assert b.report_path in s
    with open(b.report_path, encoding="utf-8-sig") as fh:
        rep = list(csv.reader(fh))
    assert rep[0] == batch.REPORT_COLUMNS and len(rep) == 5
    r = {row[1]: dict(zip(rep[0], row)) for row in rep[1:]}
    assert r["boot"]["Status"] == "done" and r["boot"]["Kind"] == "multi" and r["boot"]["Inputs"] == "5"
    assert float(r["boot"]["Height mm"]) == pytest.approx(200, rel=0.01) and r["boot"]["Quad ratio"].endswith("%")
    assert r["cup"]["Status"] == "failed" and "laser" in r["cup"]["Message"]
    assert r["walk.mp4"]["Kind"] == "video" and r["walk.mp4"]["Inputs"] == "video"
    from app.backend import history
    assert all("batch_reports" not in x["folder"] for x in history.list_runs(env / "out"))


def test_video_job_runs_multi_image(env):
    d = env / "v"
    d.mkdir()
    _clip(d / "walk.mp4")
    jobs, _ = batch.collect_jobs([], str(d))
    b = batch.Batch(jobs, settings(quality_preset="standard"), log=lambda *a: None)
    b.run()
    it = b.items[0]
    assert it["status"] == "done", it["message"]
    meta = json.load(open(os.path.join(it["folder"], "settings.json")))
    assert meta["video"]["source"] == "walk.mp4" and len(meta["video"]["frames_used"]) == 3
    assert b.rows()[0][6] == "video"
