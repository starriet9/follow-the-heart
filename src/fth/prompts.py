"""Structure definitions, prompt builder, answer formatter and parser (one query per structure).

Structure keys: 'lv', 'la' (both views); 'septum', 'lateral' (A4C); 'anterior', 'inferior'
(A2C). Wall structures map to image sides through walls.SIDE_TO_STRUCT.
"""
import json
import re

from .walls import SIDE_TO_STRUCT

VIEW_NAMES = {"2CH": "apical two-chamber", "4CH": "apical four-chamber"}

STRUCTURES = {
    "lv": ("left ventricular cavity",
           "the blood-filled cavity of the left ventricle, bounded by the endocardial border and "
           "closed at the level of the mitral valve annulus."),
    "la": ("left atrium",
           "the left atrium, the chamber on the other side of the mitral valve from the left "
           "ventricle."),
    "septum": ("mid interventricular septum",
               "the middle third, between base and apex, of the muscular wall that separates the "
               "left ventricle from the right ventricle."),
    "lateral": ("mid left ventricular lateral wall",
                "the middle third, between base and apex, of the left ventricular free wall "
                "opposite the interventricular septum."),
    "anterior": ("mid left ventricular anterior wall",
                 "the middle third, between base and apex, of the anterior wall of the left "
                 "ventricle."),
    "inferior": ("mid left ventricular inferior wall",
                 "the middle third, between base and apex, of the inferior wall of the left "
                 "ventricle."),
}

VIEW_STRUCTURES = {"4CH": ("lv", "la", "septum", "lateral"),
                   "2CH": ("lv", "la", "anterior", "inferior")}

PROMPT_TEMPLATE = (
    "This is a single frame from a transthoracic echocardiogram, {view_name} view. "
    "Locate the {name}: {definition} If you can locate it, answer with JSON "
    '{{"present": true, "bbox_2d": [x1, y1, x2, y2]}} giving exactly one bounding box in pixel '
    "coordinates of this image. If you cannot locate it, answer {{\"present\": false}}.")


def structure_for(view, key):
    """Map an index key ('lv', 'la', 'wall_l', 'wall_r') to a structure key for this view."""
    return SIDE_TO_STRUCT[view][key] if key in ("wall_l", "wall_r") else key


def index_key_for(view, struct):
    """Inverse of structure_for: structure key -> index key ('lv', 'la', 'wall_l', 'wall_r')."""
    if struct in ("lv", "la"):
        return struct
    for side, s in SIDE_TO_STRUCT[view].items():
        if s == struct:
            return side
    raise KeyError(f"{struct} is not a structure of view {view}")


def build_prompt(view, struct):
    """Prompt text for one structure in one view (struct is a structure key, e.g. 'septum')."""
    if struct not in VIEW_STRUCTURES[view]:
        raise KeyError(f"{struct} is not queried in view {view}")
    name, definition = STRUCTURES[struct]
    return PROMPT_TEMPLATE.format(view_name=VIEW_NAMES[view], name=name, definition=definition)


def format_answer(box_vlm_px):
    """Training target: '{"present": true, "bbox_2d": [x1, y1, x2, y2]}' with integer
    coordinates of the VLM-size image, or '{"present": false}' for None."""
    if box_vlm_px is None:
        return json.dumps({"present": False})
    b = [int(round(v)) for v in box_vlm_px]
    return json.dumps({"present": True, "bbox_2d": b})


_NUM = r"[-+]?\d+(?:\.\d+)?"
_FOUR = (r"\[\s*(" + _NUM + r")\s*,\s*(" + _NUM + r")\s*,\s*(" + _NUM + r")\s*,\s*(" + _NUM
         + r")\s*\]")
_BBOX_RE = re.compile(r"bbox_2d['\"]?\s*:\s*" + _FOUR)
_LIST_RE = re.compile(_FOUR)
_ABSENT_RE = re.compile(r"present['\"]?\s*:\s*false", re.IGNORECASE)


def _valid(vals):
    x1, x2 = sorted((vals[0], vals[2]))
    y1, y2 = sorted((vals[1], vals[3]))
    if x2 - x1 <= 0 or y2 - y1 <= 0:
        return None
    return [x1, y1, x2, y2]


def parse_answer(text):
    """Parse a model answer.

    Returns {"status": "box" | "declined" | "zero_area" | "unparseable",
             "box": [x1, y1, x2, y2] | None}.
    - A box comes from the first "bbox_2d": [4 numbers]; failing that, from the first list of
      4 numbers anywhere in the text. Corners are sorted (swapped corners are accepted).
      Coordinates are not clipped.
    - Without a usable box: "declined" if the text says "present": false; else "zero_area" if
      four numbers were found but give zero width or height (counted separately; IoU 0 like
      every miss); else "unparseable".
    Accepts code fences and list wrappers such as ```json [{"bbox_2d": [...]}] ```.
    """
    if not isinstance(text, str):
        return {"status": "unparseable", "box": None}
    m = _BBOX_RE.search(text) or _LIST_RE.search(text)
    box = _valid([float(x) for x in m.groups()]) if m else None
    if box is not None:
        return {"status": "box", "box": box}
    if _ABSENT_RE.search(text):
        return {"status": "declined", "box": None}
    if m:
        return {"status": "zero_area", "box": None}
    return {"status": "unparseable", "box": None}
