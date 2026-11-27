"""scripts/vlm_infer.py helpers that need no model: batching by size, resume, revision."""
import importlib.util
import os

from fth.predio import prediction_row, write_predictions

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("vlm_infer",
                                              os.path.join(REPO, "scripts", "vlm_infer.py"))
vi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vi)


def q(i, w, h):
    return {"qid": f"patient{9000 + i}_2CH_ED|lv|clean", "w": w, "h": h}


def test_batches_never_mix_sizes_and_respect_batch_size():
    qs = [q(0, 560, 448), q(1, 560, 476), q(2, 560, 448), q(3, 560, 448), q(4, 504, 560),
          q(5, 560, 476)]
    bs = list(vi.batches(vi.order_queries(qs), 2))
    assert all(len({(x["w"], x["h"]) for x in b}) == 1 for b in bs)
    assert all(len(b) <= 2 for b in bs)
    assert sorted(x["qid"] for b in bs for x in b) == sorted(x["qid"] for x in qs)


def test_done_qids_for_resume(tmp_path):
    p = str(tmp_path / "o.jsonl")
    assert vi.done_qids(p) == set()
    write_predictions(p, [prediction_row("patient0200", "2CH", "ED", "lv", "clean", "declined",
                                         None, raw='{"present": false}')])
    assert vi.done_qids(p) == {"patient0200_2CH_ED|lv|clean"}


def test_model_revision_from_snapshot_path(tmp_path):
    rev = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
    d = tmp_path / "models--x" / "snapshots" / rev
    d.mkdir(parents=True)
    assert vi.model_revision(str(d), object()) == rev
    assert vi.MIN_PIXELS <= 504 * 280 and vi.MAX_PIXELS >= 560 * 560
