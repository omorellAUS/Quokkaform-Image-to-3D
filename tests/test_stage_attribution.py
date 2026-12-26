"""Verification Suite 3: Impeller vs. Figurine split check, stage attribution, structured .3dm status, and batch telemetry."""

from __future__ import annotations

import csv
import json
import math
import os

import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.backend import batch, llm_assist, settings_store as ss
from app.backend.jobs import GenerationJob
from tests.fakes import trellis_fake


def _figurine_image() -> Image.Image:
    """Clean upright figurine-style silhouette (Optimus-like torso/head/limbs) without radial vane slots."""
    im = Image.new("RGB", (256, 256), (240, 240, 240))
    draw = ImageDraw.Draw(im)
    # Head, torso, arms, legs in mid-tones
    draw.rectangle([108, 28, 148, 66], fill=(70, 95, 165))
    draw.rectangle([88, 68, 168, 146], fill=(175, 55, 55))
    draw.rectangle([62, 74, 86, 140], fill=(165, 55, 55))
    draw.rectangle([170, 74, 194, 140], fill=(165, 55, 55))
    draw.rectangle([92, 148, 122, 228], fill=(65, 85, 155))
    draw.rectangle([134, 148, 164, 228], fill=(65, 85, 155))
    return im


def _impeller_image(blades: int = 10) -> Image.Image:
    """Synthetic impeller / turbine wheel with periodic radial blades and deep dark vane channels."""
    y, x = np.mgrid[0:256, 0:256].astype(np.float32)
    cx, cy = 128.0, 128.0
    dx, dy = x - cx, y - cy
    r = np.hypot(dx, dy)
    theta = np.arctan2(dy, dx)

    arr = np.full((256, 256, 3), 240.0, dtype=np.float32)
    # Outer shroud + hub + periodic curved blades with deep dark pockets between them
    in_wheel = r <= 96.0
    in_hub = r <= 26.0
    in_rim = (r >= 88.0) & (r <= 96.0)
    spiral = np.sin(blades * theta + 0.04 * r)
    on_blade = in_wheel & (spiral > 0.25)

    # Deep dark enclosed vane channels
    arr[in_wheel] = (18.0, 20.0, 24.0)
    # Bright metallic blades, hub, and rim
    arr[on_blade | in_hub | in_rim] = (185.0, 192.0, 202.0)
    return Image.fromarray(arr.astype(np.uint8), mode="RGB")


def test_impeller_vs_figurine_deep_pocket_detector():
    fig_rec = llm_assist.analyze_offline([_figurine_image()], goal="freeform_cad")
    imp_rec = llm_assist.analyze_offline([_impeller_image()], goal="freeform_cad")

    assert fig_rec.deep_pocket_risk == "none"
    assert imp_rec.deep_pocket_risk in ("moderate", "high")
    assert imp_rec.deep_pocket_risk == "high"

    md = llm_assist.format_recommendation_md(imp_rec)
    assert "518x518" in md
    assert "GLB" in md
    assert "MeshSolid" in md
    assert "impeller_param_fit.py" in md
    assert "impeller_blade_sweep.py" in md


def test_impeller_vs_figurine_history_stage_attribution(tmp_path, monkeypatch):
    monkeypatch.setenv("IMG3D_OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("IMG3D_CONFIG_DIR", str(tmp_path / "cfg"))
    trellis_fake.install(monkeypatch)

    def _run_case(name: str, img: Image.Image) -> dict:
        rec = llm_assist.analyze_offline([img], goal="freeform_cad")
        settings = dict(
            ss.DEFAULTS,
            remove_bg=False,
            texture_mode="none",
            render_video=False,
            auto_select=False,
            target_size_mm=100.0,
            size_axis="z",
            export_quads=True,
            quad_faces=400,
            quad_align=True,
            quad_group_flat=True,
            cad_nurbs=True,
            hard_surface=True,
            hard_surface_strength=0.5,
        )
        job = GenerationJob(
            [img],
            settings,
            name=name,
            save=True,
            output_dir=str(tmp_path / "out"),
            kind="single",
            meta={"llm_assist": rec.metadata()},
        )
        job.generate()
        job.finish()
        return json.loads((job.run.folder / "settings.json").read_text(encoding="utf-8"))

    fig_meta = _run_case("figurine", _figurine_image())
    imp_meta = _run_case("impeller", _impeller_image())

    for meta in (fig_meta, imp_meta):
        assert "stages" in meta
        stages = meta["stages"]
        for key in ("raw_trellis", "sharpen", "cad_rebuild", "cad_quads", "cad_3dm"):
            assert key in stages, key
        assert stages["raw_trellis"]["status"] == "ok"
        assert stages["raw_trellis"]["faces"] > 0
        assert stages["sharpen"]["status"] == "ok"
        assert stages["cad_rebuild"]["status"] in ("rebuilt", "skipped", "failed")
        assert stages["cad_quads"]["status"] == "ok"
        assert stages["cad_quads"]["quads"] > 0
        assert stages["cad_3dm"]["status"] in ("fitted", "partial", "na")
        assert isinstance(stages["cad_3dm"]["note"], str) and stages["cad_3dm"]["note"]
        assert meta["llm_assist"]["source"] == "offline_rules"
        assert "attn_backend" in meta

    # Figurine has no deep-pocket warning; impeller surfaces explicit deep-pocket warning in History
    assert fig_meta["llm_assist"]["deep_pocket_risk"] == "none"
    assert "deep_pocket_warning" not in fig_meta["llm_assist"]

    assert imp_meta["llm_assist"]["deep_pocket_risk"] == "high"
    warn = imp_meta["llm_assist"]["deep_pocket_warning"]
    assert "518x518" in warn and "GLB" in warn and "MeshSolid" in warn
    assert "impeller_param_fit.py" in warn and "impeller_blade_sweep.py" in warn


def test_batch_csv_records_attn_backend_and_peak_vram(tmp_path, monkeypatch):
    monkeypatch.setenv("IMG3D_OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("IMG3D_CONFIG_DIR", str(tmp_path / "cfg"))
    batch._active = None
    trellis_fake.install(monkeypatch)
    monkeypatch.setattr(batch.selection, "release", lambda: None)
    monkeypatch.setattr(batch.background, "release_session", lambda: None)

    p = tmp_path / "part.png"
    _figurine_image().save(p)
    jobs, _ = batch.collect_jobs([str(p)], "")
    b = batch.Batch(
        jobs,
        dict(ss.DEFAULTS, remove_bg=False, texture_mode="none", render_video=False, auto_select=False, formats=["stl"]),
        log=lambda *a: None,
    )
    b.run()
    assert b.report_path and os.path.isfile(b.report_path)
    with open(b.report_path, encoding="utf-8-sig") as fh:
        rows = list(csv.reader(fh))
    assert "attn_backend" in rows[0] and "peak_vram_mb" in rows[0]
    row = dict(zip(rows[0], rows[1]))
    assert row["Status"] == "done"
    assert row["attn_backend"] in ("flash_attn", "xformers", "sdpa", "naive")
