"""Shared naming and building blocks for the prepared data (scripts/prep_data.py and the arms).

Names
- frame key: '<pid>_<view>_<phase>' (e.g. 'patient0001_2CH_ED').
- query structures (index keys): 'lv', 'la', 'wall_l', 'wall_r'. The prompt uses the
  anatomical wall name of the view (prompts.structure_for).
- conditions: 'clean' and four warp conditions 'warp_<lv|la>_<110|090>'; under a warp condition
  only the warped chamber is queried.
- qid: '<key>|<struct>|<cond>'.
- warped image name: '<key>_warp_<lv|la>_<110|090>' (also the key of its segmentation array).
- warp truth key: '<key>|<struct>|<110|090>'.
"""
from .boxes import tight_box
from .io import DEFAULT_ROOT, load_split
from .prompts import build_prompt, format_answer, structure_for
from .sizing import box_to_vlm
from .walls import wall_segments

QUERY_STRUCTS = ("lv", "la", "wall_l", "wall_r")
CHAMBERS = ("lv", "la")
CHAMBER_LABELS = {"lv": 1, "la": 3}
WARP_SCALES = {"110": 1.10, "090": 0.90}
# condition -> (warped chamber, scale tag)
WARP_CONDS = {f"warp_{s}_{t}": (s, t) for t in ("110", "090") for s in CHAMBERS}
CONDS = ("clean",) + tuple(WARP_CONDS)
# display-only clip frames (half-sequences): phase 'f<NN>' = stored frame index, cond 'clip'
CLIP_COND = "clip"
CLIP_STRUCTS = ("lv", "la")
# detector class ids (0 = background)
DET_CLASS = {"lv": 1, "la": 2, "wall_l": 3, "wall_r": 4}
DET_STRUCT = {v: k for k, v in DET_CLASS.items()}
SEG_H, SEG_W = 288, 384
TRAIN_SPLIT = "train"


def frame_key(pid, view, phase):
    return f"{pid}_{view}_{phase}"


def clip_phase(idx):
    return f"f{idx:02d}"


def make_qid(key, struct, cond):
    return f"{key}|{struct}|{cond}"


def parse_qid(qid):
    key, struct, cond = qid.split("|")
    return key, struct, cond


def warp_name(key, struct, tag):
    return f"{key}_warp_{struct}_{tag}"


def warp_truth_key(key, struct, tag):
    return f"{key}|{struct}|{tag}"


def split_patients(split, root=DEFAULT_ROOT):
    """Patient list of one split in file order. 'test' goes through the seal of io.load_split
    (raises SealedSplitError unless FTH_UNSEAL_TEST=1)."""
    if split == "test":
        return load_split(root, include_test=True)["test"]
    if split not in ("train", "val"):
        raise ValueError(f"unknown split {split!r}")
    return load_split(root)[split]


def ref_boxes(msk):
    """Reference boxes in original pixels: {'lv', 'la', 'wall_l', 'wall_r'} (None if missing).
    Same construction as scripts/build_index.py (tight boxes; wall box only if it exists)."""
    out = {"lv": tight_box(msk == 1), "la": tight_box(msk == 3)}
    ws = wall_segments(msk)
    for sd in ("wall_l", "wall_r"):
        out[sd] = ws[sd]["box"] if ws[sd]["exists"] else None
    return out


def query_prompt(view, struct):
    """Prompt for an index-key structure ('lv', 'la', 'wall_l', 'wall_r') in a view."""
    return build_prompt(view, structure_for(view, struct))


def lf_row(image_path, view, struct, box_px, W, H):
    """One LLaMA-Factory sharegpt sample. box_px: original-pixel box (None -> decline answer)."""
    ans = format_answer(box_to_vlm(box_px, W, H))
    return {"messages": [{"role": "user", "content": "<image>" + query_prompt(view, struct)},
                         {"role": "assistant", "content": ans}],
            "images": [image_path]}


def lf_row_vlm(image_path, view, struct, box_vlm):
    """As lf_row, with the answer box already in VLM-size pixels (e.g. a detector box)."""
    return {"messages": [{"role": "user", "content": "<image>" + query_prompt(view, struct)},
                         {"role": "assistant", "content": format_answer(box_vlm)}],
            "images": [image_path]}


def lf_dataset_info(names=("camus_A", "camus_B", "camus_C")):
    tags = {"role_tag": "role", "content_tag": "content", "user_tag": "user",
            "assistant_tag": "assistant"}
    return {n: {"file_name": f"{n}.json", "formatting": "sharegpt",
                "columns": {"messages": "messages", "images": "images"}, "tags": dict(tags)}
            for n in names}
