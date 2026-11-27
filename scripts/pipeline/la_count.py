"""Count frames with an LA mask in a frame index (PRESPEC section 3: information on whether the
50 test patients are those of the cited work, which reports 197 = 99 A2C + 98 A4C).

Usage: python -I scripts/pipeline/la_count.py --index data/derived/index_test.json [--out JSON]
Never fails on a mismatch; it only reports.
"""
import argparse
import json

REFERENCE = {"total": 197, "2CH": 99, "4CH": 98}


def count(index):
    out = {"frames": len(index), "with_la": 0, "2CH": 0, "4CH": 0}
    for r in index:
        if r["box_px"].get("la") is not None:
            out["with_la"] += 1
            out[r["view"]] += 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    c = count(json.load(open(a.index)))
    res = {"counted": c, "reference_cited_work": REFERENCE,
           "matches": c["with_la"] == REFERENCE["total"] and c["2CH"] == REFERENCE["2CH"]
           and c["4CH"] == REFERENCE["4CH"],
           "note": "information only; changes nothing in the analysis (PRESPEC section 3)"}
    print(f"frames with an LA mask: {c['with_la']} of {c['frames']} (A2C {c['2CH']}, A4C "
          f"{c['4CH']}); cited work: 197 (A2C 99, A4C 98); "
          f"{'MATCH' if res['matches'] else 'DIFFERENT'}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
