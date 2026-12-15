"""Score models on local item files in JevBench's format, reusing the JevBench scorer unchanged.

Usage: python3 geneval/eval_items.py --items geneval/items/policy.jsonl [--out runs/x.jsonl] model [model ...]
"""
import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from eval_general_decisions import WARMUP, post, request_chars, score_item, summarize


def load_items(paths, max_chars):
    items = []
    skipped = 0
    for path in paths:
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                item = json.loads(line)
                if request_chars(item) > max_chars:
                    skipped += 1
                    continue
                items.append(item)
    return items, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--base-url", default="http://localhost:11434")
    ap.add_argument("--max-request-chars", type=int, default=4000)
    ap.add_argument("--out", help="write one JSON record per item and model")
    ap.add_argument("models", nargs="+")
    a = ap.parse_args()

    items, skipped = load_items(a.items, a.max_request_chars)
    print(f"{len(items)} items, {skipped} skipped as too long")
    out = open(a.out, "w") if a.out else None
    print(f"{'model':18s} {'family':12s} {'n':>5s} {'fail':>4s} {'acc':>5s} {'chance':>6s} {'p_corr':>6s}")
    for model in a.models:
        post(a.base_url, {"model": model, "keep_alive": -1, **WARMUP})
        by_family = collections.defaultdict(list)
        all_recs = []
        for item in items:
            rec = score_item(a.base_url, model, item)
            rec["group"] = item.get("group")
            rec["meta"] = item.get("meta")
            by_family[item["family"]].append(rec)
            all_recs.append(rec)
            if out:
                out.write(json.dumps(rec) + "\n")
                out.flush()
        names = sorted(by_family)
        names.append("all")
        for name in names:
            group = all_recs if name == "all" else by_family[name]
            s = summarize(group)
            print(f"{model:18s} {name:12s} {s['n']:5d} {s['failed']:4d} {s['accuracy']:5.2f} "
                  f"{s['chance']:6.2f} {s['p_correct']:6.2f}", flush=True)


if __name__ == "__main__":
    main()