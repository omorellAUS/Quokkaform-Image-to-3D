"""
Video input: a 10-15 s walk-around clip of one object -> a few sharp,
evenly spread frames for the multi-image pipeline.

1. read_frames():  decode with OpenCV (FFmpeg backend in the opencv
   wheels; phone rotation metadata applied), falling back to imageio-ffmpeg.
   At most SAMPLE_FPS frames per second and MAX_SAMPLES in total are kept,
   scaled to at most 1024 px.
2. sharpness (variance of the Laplacian, views.sharpness) per frame;
   frames below BLURRY_FRACTION of the median are dropped as blurry, and a
   frame that looks almost the same as the last kept one (mean absolute
   difference of 32x32 grey thumbnails < DUPLICATE_DIFF) is a near
   duplicate: the sharper of the two is kept.
3. pick_evenly(): the clip is cut into N equal time slots and of the
   sharp frames of each slot the one nearest its middle is taken (N from the quality preset:
   Draft 1, Standard 3, High 8), so the views go round the object.

The UI shows the chosen frames; the user can untick any before Generate.
CPU only.
"""

import os
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from . import views

VIDEO_EXTS = (".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm")
SAMPLE_FPS = 4.0
MAX_SAMPLES = 90
MAX_SIDE = 1024
BLURRY_FRACTION = 0.5
DUPLICATE_DIFF = 2.0
MAX_SECONDS = 120.0


def is_video(path) -> bool:
    return str(path or "").lower().endswith(VIDEO_EXTS)


def _resize(rgb: np.ndarray, max_side: int = MAX_SIDE) -> np.ndarray:
    import cv2

    h, w = rgb.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        rgb = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return rgb


def _read_cv2(path: str, sample_fps: float, max_samples: int):
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        fps = fps if 1 <= fps <= 240 else 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = total / fps if total > 0 else None
        step = max(1, int(round(fps / sample_fps)))
        if total > 0 and total / step > max_samples:
            step = int(np.ceil(total / max_samples))
        out, i = [], 0
        while len(out) < max_samples and i < (total or 10 ** 7) and i / fps <= MAX_SECONDS:
            if not cap.grab():
                break
            if i % step == 0:
                ok, bgr = cap.retrieve()
                if ok and bgr is not None:
                    out.append((i / fps, _resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))))
            i += 1
        return out, (duration or i / fps)
    finally:
        cap.release()


def _read_imageio(path: str, sample_fps: float, max_samples: int):
    import imageio.v2 as iio

    rd = iio.get_reader(path, "ffmpeg")
    try:
        meta = rd.get_meta_data()
        fps = float(meta.get("fps") or 30.0)
        step = max(1, int(round(fps / sample_fps)))
        out, i = [], 0
        for frame in rd:
            if i % step == 0:
                out.append((i / fps, _resize(np.asarray(frame)[..., :3])))
                if len(out) >= max_samples:
                    break
            i += 1
            if i / fps > MAX_SECONDS:
                break
        return out, float(meta.get("duration") or i / fps)
    finally:
        rd.close()


def read_frames(path: str, sample_fps: float = SAMPLE_FPS, max_samples: int = MAX_SAMPLES
                ) -> Tuple[List[Tuple[float, np.ndarray]], float]:
    """[(time s, RGB uint8)], duration s. ValueError if the file cannot be decoded."""
    if not path or not os.path.isfile(path):
        raise ValueError(f"Video not found: {path}")
    res = None
    try:
        res = _read_cv2(path, sample_fps, max_samples)
    except Exception:
        res = None
    if not res or not res[0]:
        try:
            res = _read_imageio(path, sample_fps, max_samples)
        except Exception as e:
            raise ValueError(f"Could not read the video ({type(e).__name__}: {e}). Use an MP4 (H.264) or MOV "
                             "file.") from None
    if not res or not res[0]:
        raise ValueError("The video has no readable frames. Use an MP4 (H.264) or MOV file.")
    return res


def _thumb(rgb: np.ndarray) -> np.ndarray:
    import cv2

    g = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY)
    return cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)


def filter_frames(frames: Sequence[np.ndarray], sharp: Sequence[float]) -> Tuple[List[int], dict]:
    """Indices of frames that are neither blurry nor near duplicates, + counts."""
    sharp = np.asarray(sharp, dtype=np.float64)
    med = float(np.median(sharp)) if len(sharp) else 0.0
    sharp_ok = [i for i in range(len(frames)) if sharp[i] >= BLURRY_FRACTION * med]
    kept: List[int] = []
    last = None
    dups = 0
    for i in sharp_ok:
        t = _thumb(frames[i])
        if last is not None and float(np.abs(t - last[1]).mean()) < DUPLICATE_DIFF:
            dups += 1
            if sharp[i] > sharp[last[0]]:
                kept[-1] = i
                last = (i, t)
            continue
        kept.append(i)
        last = (i, t)
    return kept, dict(blurry=len(frames) - len(sharp_ok), duplicates=dups)


def pick_evenly(times: Sequence[float], sharp: Sequence[float], n: int,
                span: Optional[Tuple[float, float]] = None) -> List[int]:
    """n positions: the sharpest frame in each of n equal time slots (sorted by time)."""
    k = len(times)
    if n >= k:
        return list(range(k))
    if n <= 0 or k == 0:
        return []
    t = np.asarray(times, dtype=np.float64)
    s = np.asarray(sharp, dtype=np.float64)
    lo, hi = span or (t.min(), t.max())
    edges = np.linspace(lo, hi + 1e-9, n + 1)
    chosen = []
    for a, b in zip(edges[:-1], edges[1:]):
        idx = [i for i in range(k) if a <= t[i] < b and i not in chosen]
        if idx:  # among the sharp ones of the slot, the one nearest its middle
            top = max(s[i] for i in idx)
            good = [i for i in idx if s[i] >= 0.7 * top]
            chosen.append(min(good, key=lambda i: abs(t[i] - (a + b) / 2)))
    rest = sorted((i for i in range(k) if i not in chosen), key=lambda i: -s[i])
    chosen += rest[: n - len(chosen)]
    return sorted(chosen, key=lambda i: t[i])


def extract(path: str, preset: str = views.DEFAULT_PRESET, n: Optional[int] = None) -> dict:
    """Video -> {frames: [PIL RGB], times: [s], labels, note, stats}."""
    preset = views.check_preset(preset)
    n = n or views.PRESETS[preset]["max"]
    samples, duration = read_frames(path)
    times = [t for t, _ in samples]
    frames = [f for _, f in samples]
    sharp = [views.sharpness(f) for f in frames]
    kept, st = filter_frames(frames, sharp)
    if not kept:
        kept = list(range(len(frames)))
    span = (min(times), max(times))
    pos = pick_evenly([times[i] for i in kept], [sharp[i] for i in kept], n, span)
    chosen = [kept[p] for p in pos]
    label = views.PRESETS[preset]["label"].split(" (")[0]
    note = (f"Video: {duration:.1f} s, {len(frames)} frames sampled, {st['blurry']} blurry and "
            f"{st['duplicates']} near-duplicate dropped; {len(chosen)} evenly spread sharp frame(s) chosen "
            f"({label} preset).")
    if duration < 3:
        note += " The clip is very short: walk all the way round the object (10-15 s)."
    elif duration > 30:
        note += " Long clip: 10-15 s of one slow walk-around is enough."
    return dict(frames=[Image.fromarray(frames[i]) for i in chosen], times=[round(times[i], 2) for i in chosen],
                labels=[f"Frame {j + 1} ({times[i]:.1f} s)" for j, i in enumerate(chosen)], note=note,
                stats=dict(duration=round(duration, 2), sampled=len(frames), **st, chosen=len(chosen),
                           source=os.path.basename(path)))
