"""
Gradio callbacks for 'Select object' (SAM 2 clicks), kept out of main.py.

Session state (gr.State), keyed by photo content so a selection survives
adding/removing other photos in the gallery:

    {"order": [key, ...],                       # photos in upload order
     "items": {key: {"image": PIL (original),
                     "actions": [("pt", x, y, label) | ("corner", x, y) | ("box", x0, y0, x1, y1)],
                     "mask": bool array (working res) or None,
                     "score": float}}}

Coordinates in actions are original-photo pixels; the editor shows the
working-resolution overlay (longest side <= 1024), so clicks are scaled.
"""

from typing import List, Optional, Tuple

import gradio as gr
import numpy as np

from app.backend import selection as sam
from app.backend.background import working_image

MODES = [("Keep (+)", "keep"), ("Remove (−)", "remove"), ("Box (2 clicks)", "box")]


def _gallery_images(multi_images):
    """PIL images from a gr.Gallery value (items are (image, caption) pairs)."""
    return [item[0] if isinstance(item, (tuple, list)) else item for item in (multi_images or [])]


def _empty_state():
    return {"order": [], "items": {}}


def _prompts(actions) -> Tuple[list, Optional[list], Optional[tuple]]:
    """actions -> (points, box, pending corner)."""
    points, box, pending = [], None, None
    for a in actions:
        if a[0] == "pt":
            points.append((a[1], a[2], a[3]))
        elif a[0] == "corner":
            pending = (a[1], a[2])
        elif a[0] == "box":
            box, pending = list(a[1:5]), None
    return points, box, pending


def _recompute(item) -> None:
    points, box, _ = _prompts(item["actions"])
    if not any(p[2] == sam.KEEP for p in points) and box is None:
        item["mask"], item["score"] = None, 0.0
        return
    try:
        item["mask"], item["score"] = sam.predict_mask(item["image"], points, box)
    except ImportError as e:
        raise gr.Error(
            f"SAM 2 is not installed ({e}). Close the app and run start.bat again to install it."
        ) from None


def _photo_index(state, photo) -> int:
    try:
        i = int(str(photo).split()[-1]) - 1
    except (TypeError, ValueError, IndexError):
        i = 0
    return max(0, min(i, len(state["order"]) - 1))


def _view(state, photo):
    """(overlay image, status markdown) for the photo being edited."""
    if not state or not state["order"]:
        return None, "Upload a photo first."
    i = _photo_index(state, photo)
    item = state["items"][state["order"][i]]
    points, box, pending = _prompts(item["actions"])
    img = sam.overlay(item["image"], item["mask"], points, box, pending)
    n_keep = sum(1 for p in points if p[2] == sam.KEEP)
    lines = [f"**Photo {i + 1} of {len(state['order'])}**: "]
    if item["mask"] is not None:
        frac = item["mask"].mean() * 100
        lines[0] += (
            f"{n_keep} keep, {len(points) - n_keep} remove point(s){', box' if box else ''}; "
            f"selected area {frac:.0f}% of the photo (SAM score {item['score']:.2f}). "
            "This selection replaces automatic background removal for this photo."
        )
    elif points and pending is None:
        lines[0] += "add a Keep point (or a box) on the object."
    elif pending is None:
        lines[0] += "no selection, automatic background removal is used. Click the object to select it."
    if pending is not None:
        lines[0] += " Box: click the opposite corner."
    sel = [str(k + 1) for k, key in enumerate(state["order"]) if state["items"][key]["mask"] is not None]
    if len(state["order"]) > 1:
        lines.append(f"Photos with a selection: {', '.join(sel) if sel else 'none'}.")
    return img, "\n\n".join(lines)


def load(input_mode, input_image, multi_images, state):
    """Rebuild the photo list after an upload; keeps selections of photos that are still there."""
    images = _gallery_images(multi_images) if input_mode == "multi" else ([input_image] if input_image is not None else [])
    old = (state or _empty_state())["items"]
    new = _empty_state()
    for im in images:
        key = sam.image_key(im)
        if key in new["items"]:
            continue
        new["order"].append(key)
        new["items"][key] = old.get(key) or {"image": im, "actions": [], "mask": None, "score": 0.0}
    choices = [f"Photo {i + 1}" for i in range(len(new["order"]))]
    photo = choices[0] if choices else None
    img, status = _view(new, photo)
    return new, gr.update(choices=choices, value=photo), img, status


def switch(state, photo):
    return _view(state, photo)


def click(state, photo, mode, x, y):
    """Add a click at (x, y) in the editor image's pixels and update the mask."""
    if not state or not state["order"]:
        raise gr.Error("Upload a photo first.")
    item = state["items"][state["order"][_photo_index(state, photo)]]
    s = working_image(item["image"]).width / item["image"].width
    x, y = float(x) / s, float(y) / s
    x = min(max(x, 0.0), item["image"].width - 1.0)
    y = min(max(y, 0.0), item["image"].height - 1.0)
    if mode == "box":
        _, _, pending = _prompts(item["actions"])
        if pending is None:
            item["actions"].append(("corner", x, y))
            return (state, *_view(state, photo))
        x0, y0 = pending
        item["actions"].append(("box", min(x0, x), min(y0, y), max(x0, x), max(y0, y)))
    else:
        item["actions"].append(("pt", x, y, sam.KEEP if mode != "remove" else sam.REMOVE))
    _recompute(item)
    return (state, *_view(state, photo))


def on_select(state, photo, mode, evt: gr.SelectData):
    x, y = evt.index[0], evt.index[1]
    return click(state, photo, mode, x, y)


def undo(state, photo):
    if not state or not state["order"]:
        return (state, *_view(state, photo))
    item = state["items"][state["order"][_photo_index(state, photo)]]
    if item["actions"]:
        last = item["actions"].pop()
        if last[0] == "box":  # a box goes together with its first corner
            if item["actions"] and item["actions"][-1][0] == "corner":
                item["actions"].pop()
        if last[0] != "corner":
            _recompute(item)
    return (state, *_view(state, photo))


def clear(state, photo):
    if state and state["order"]:
        item = state["items"][state["order"][_photo_index(state, photo)]]
        item["actions"], item["mask"], item["score"] = [], None, 0.0
    return (state, *_view(state, photo))


def selections_for(images: List, state) -> List[Optional[dict]]:
    """Per-image selections for processor.* (None = automatic)."""
    out = []
    items = (state or _empty_state())["items"]
    for im in images:
        item = items.get(sam.image_key(im)) if items else None
        if item is None or item["mask"] is None:
            out.append(None)
            continue
        points, box, _ = _prompts(item["actions"])
        out.append({"mask": item["mask"], "points": points, "box": box})
    return out
