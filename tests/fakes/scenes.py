"""Synthetic photos for the CPU tests (turntable scenes, blurred / shifted frames)."""
import math

import numpy as np


def turntable_scene(W=800, H=600, cx=400, cy=420, a=300, b=80, obj=(330, 150, 470, 430), noise=0.0,
                    thick=0, seed=0, disc=True, bg=235):
    """Light backdrop, grey turntable ellipse (half axes a, b), a dark box 'object' on it.
    Returns (rgb uint8 HxWx3, object mask bool HxW)."""
    import cv2

    img = np.full((H, W, 3), bg, np.uint8)
    if disc:
        if thick:
            cv2.ellipse(img, (cx, cy + thick), (a, b), 0, 0, 360, (90, 90, 90), -1)
        cv2.ellipse(img, (cx, cy), (a, b), 0, 0, 360, (150, 150, 150), -1)
    x0, y0, x1, y1 = obj
    cv2.rectangle(img, (x0, y0), (x1, y1), (40, 60, 160), -1)
    mask = np.zeros((H, W), bool)
    mask[y0:y1 + 1, x0:x1 + 1] = True
    if noise:
        rng = np.random.default_rng(seed)
        img = np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return img, mask


def object_on_turntable(diameter_mm=300.0, height_mm=150.0, width_mm=80.0, elevation_deg=20.0,
                        major_px=600, W=800, H=600, **kw):
    """A scene with known geometry: the object's projected height is height*cos(elevation)."""
    mpp = diameter_mm / major_px
    a = major_px // 2
    b = int(round(a * math.sin(math.radians(elevation_deg))))
    cx, cy = W // 2, int(H * 0.72)
    w_px = int(round(width_mm / mpp))
    h_px = int(round(height_mm * math.cos(math.radians(elevation_deg)) / mpp))
    y1 = cy + b // 4
    obj = (cx - w_px // 2, y1 - h_px + 1, cx - w_px // 2 + w_px - 1, y1)
    return turntable_scene(W=W, H=H, cx=cx, cy=cy, a=a, b=b, obj=obj, **kw)


def textured(seed=0, H=240, W=320):
    """Random-ish but smooth image (sharp edges) for sharpness / diversity tests."""
    rng = np.random.default_rng(seed)
    img = np.zeros((H, W, 3), np.uint8)
    for _ in range(25):
        x, y = rng.integers(0, W - 40), rng.integers(0, H - 40)
        w, h = rng.integers(10, 60), rng.integers(10, 60)
        img[y:y + h, x:x + w] = rng.integers(0, 255, 3)
    return img
