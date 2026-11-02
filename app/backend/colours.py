"""Colour values from the UI (gr.ColorPicker gives '#rrggbb' or 'rgba(...)')."""


def parse_colour(value) -> tuple:
    """'#rrggbb' / 'rgb(r, g, b)' / (r, g, b) -> (r, g, b) ints 0-255."""
    if isinstance(value, (tuple, list)) and len(value) >= 3:
        return tuple(int(min(255, max(0, round(float(v))))) for v in value[:3])
    v = str(value or "#000000").strip().lower()
    if v.startswith("rgb"):
        parts = v[v.index("(") + 1: v.rindex(")")].split(",")[:3]
        return tuple(int(min(255, max(0, round(float(p))))) for p in parts)
    v = v.lstrip("#")
    if len(v) == 3:
        v = "".join(c * 2 for c in v)
    if len(v) != 6 or any(c not in "0123456789abcdef" for c in v):
        raise ValueError(f"Not a colour: {value!r} (use e.g. #000000).")
    return tuple(int(v[i:i + 2], 16) for i in (0, 2, 4))
