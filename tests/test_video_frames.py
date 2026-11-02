"""Video input: frame sampling, blur / duplicate filtering and even picking on synthetic clips."""
import numpy as np
import pytest

from app.backend import video_frames as vf, views
from tests.fakes.scenes import textured


def _write_clip(path, frames, fps=10):
    import imageio.v2 as iio

    w = iio.get_writer(str(path), fps=fps, codec="libx264", quality=9, macro_block_size=1)
    for f in frames:
        w.append_data(f)
    w.close()


def _walkaround(n=120, blur_every=5, still=(40, 60)):
    """A 'turning' textured scene: the pattern shifts every frame; every blur_every-th frame
    is motion-blurred; frames in `still` repeat the same picture (camera stopped)."""
    import cv2

    base = np.concatenate([textured(s, H=240, W=320) for s in range(4)], axis=1)  # 1280 wide strip
    out, blurred = [], set()
    for i in range(n):
        x = int(i * (base.shape[1] - 320) / n) if not (still[0] <= i < still[1]) else int(still[0] * (base.shape[1] - 320) / n)
        f = np.ascontiguousarray(base[:, x:x + 320])
        if blur_every and i % blur_every == 2:
            f = cv2.blur(f, (25, 1))
            blurred.add(i)
        out.append(f)
    return out, blurred


def test_pick_evenly_spreads():
    times = list(np.arange(0, 12, 0.25))
    sharp = [1.0] * len(times)
    pos = vf.pick_evenly(times, sharp, 4)
    picked = [times[p] for p in pos]
    assert len(picked) == 4 and picked[0] < 3 and picked[-1] >= 9
    assert all(b - a >= 2 for a, b in zip(picked, picked[1:]))
    assert vf.pick_evenly(times[:3], sharp[:3], 8) == [0, 1, 2]


def test_filter_drops_blurry_and_duplicates():
    frames, blurred = _walkaround(60, still=(20, 30))
    sharp = [views.sharpness(f) for f in frames]
    kept, st = vf.filter_frames(frames, sharp)
    assert not set(kept) & blurred
    assert st["blurry"] >= len(blurred) * 0.8
    assert st["duplicates"] >= 5                    # the camera stood still for 10 frames
    assert sum(1 for i in kept if 20 <= i < 30) <= 1


@pytest.mark.parametrize("preset,n", [("draft", 1), ("standard", 3), ("high", 8)])
def test_extract_from_mp4(tmp_path, preset, n):
    frames, blurred = _walkaround(120)
    clip = tmp_path / "walk.mp4"
    _write_clip(clip, frames, fps=10)                # 12 s
    out = vf.extract(str(clip), preset)
    assert len(out["frames"]) == n and len(out["labels"]) == n
    assert out["stats"]["duration"] == pytest.approx(12, abs=0.5)
    assert out["frames"][0].size == (320, 240)
    if n > 1:
        assert out["times"] == sorted(out["times"]) and out["times"][-1] - out["times"][0] > 6
    assert "evenly spread" in out["note"] and "12.0 s" in out["note"]
    # chosen frames are sharp ones (blurred frames sit at index % 5 == 2 -> t*10 % 5 == 2)
    for t in out["times"]:
        assert round(t * 10) not in blurred


def test_bad_video(tmp_path):
    p = tmp_path / "x.mp4"
    p.write_bytes(b"not a video")
    with pytest.raises(ValueError, match="video"):
        vf.extract(str(p))
    with pytest.raises(ValueError, match="not found"):
        vf.read_frames(str(tmp_path / "missing.mov"))
    assert vf.is_video("A.MOV") and not vf.is_video("a.png")


def test_extract_from_mov(tmp_path):
    frames, _ = _walkaround(100)
    clip = tmp_path / "walk.MOV"
    _write_clip(clip, frames, fps=10)
    out = vf.extract(str(clip), "standard")
    assert len(out["frames"]) == 3 and out["stats"]["source"] == "walk.MOV"
