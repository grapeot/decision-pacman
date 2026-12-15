"""Summarize geneval result files: answer bias, accuracy by change type, pair accuracy,
pair ranking accuracy, cluster-bootstrap confidence intervals, and paired comparisons
against a reference model.

Usage: python3 geneval/analyze.py --ref runs/geneval_policy_base.jsonl runs/geneval_policy_*.jsonl
"""
import argparse
import collections
import json
import math
import random


def load(path):
    recs = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                recs[r["id"]] = r
    return recs


def group_ids(recs):
    groups = collections.defaultdict(list)
    for item_id, r in recs.items():
        groups[r["group"]].append(item_id)
    return groups


def cluster_bootstrap(groups, stat, n_boot=2000, seed=0):
    """95% interval of stat(item ids) when whole groups are resampled with replacement."""
    rng = random.Random(seed)
    names = sorted(groups)
    values = []
    for _ in range(n_boot):
        ids = []
        for _ in range(len(names)):
            ids.extend(groups[rng.choice(names)])
        values.append(stat(ids))
    values.sort()
    return values[int(0.025 * n_boot)], values[int(0.975 * n_boot) - 1]


def mcnemar(b, c):
    """Exact two-sided McNemar test from the two discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    tail = 0
    for i in range(min(b, c) + 1):
        tail += math.comb(n, i)
    return min(1.0, 2 * tail / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="result file of the reference model (e.g. the base model)")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    ref = load(a.ref)
    groups = group_ids(ref)

    for path in a.files:
        recs = load(path)
        if set(recs) != set(ref):
            print(f"{path}: item ids differ from the reference, skipped")
            continue
        model = next(iter(recs.values()))["model"]
        all_ids = sorted(recs)

        def accuracy(ids):
            total = 0
            for i in ids:
                total += recs[i]["correct"]
            return total / len(ids)

        lo, hi = cluster_bootstrap(groups, accuracy)
        p_corr = 0.0
        n_yes = 0
        yes_items = []
        no_items_by_change = collections.defaultdict(list)
        no_items = []
        for i in all_ids:
            r = recs[i]
            p_corr += r["p_correct"]
            if r["predicted"] == "yes":
                n_yes += 1
            if r["expected"] == "yes":
                yes_items.append(i)
            else:
                no_items.append(i)
                no_items_by_change[r["meta"]["change"]].append(i)
        pairs_correct = 0
        for name, ids in groups.items():
            both = True
            for i in ids:
                if not recs[i]["correct"]:
                    both = False
            if both:
                pairs_correct += 1

        # Threshold-free discrimination: within each pair, is P(yes) higher on the yes item?
        pairs_ranked = 0.0
        margin = 0.0
        for name, ids in groups.items():
            p_yes = {}
            for i in ids:
                r = recs[i]
                if r["expected"] == "yes":
                    p_yes["yes"] = r["p_correct"]
                else:
                    p_yes["no"] = 1 - r["p_correct"]
            margin += p_yes["yes"] - p_yes["no"]
            if p_yes["yes"] > p_yes["no"]:
                pairs_ranked += 1
            elif p_yes["yes"] == p_yes["no"]:
                pairs_ranked += 0.5

        print(f"== {model}")
        print(f"  acc {accuracy(all_ids):.3f}  95% CI [{lo:.3f}, {hi:.3f}]  p_corr {p_corr / len(all_ids):.3f}")
        print(f"  yes rate {n_yes / len(all_ids):.3f}  acc on yes items {accuracy(yes_items):.3f}  "
              f"acc on no items {accuracy(no_items):.3f}  pair acc {pairs_correct / len(groups):.3f}")
        line = "  no items by change:"
        for change in sorted(no_items_by_change):
            ids = no_items_by_change[change]
            line += f"  {change} {accuracy(ids):.3f} (n={len(ids)})"
        print(line)
        print(f"  pair rank {pairs_ranked / len(groups):.3f}  mean P(yes) margin {margin / len(groups):+.4f}")

        if path == a.ref:
            continue

        def diff(ids):
            total = 0
            for i in ids:
                total += recs[i]["correct"] - ref[i]["correct"]
            return total / len(ids)

        dlo, dhi = cluster_bootstrap(groups, diff)
        b = 0
        c = 0
        for i in all_ids:
            if ref[i]["correct"] and not recs[i]["correct"]:
                b += 1
            if recs[i]["correct"] and not ref[i]["correct"]:
                c += 1
        print(f"  vs ref: diff {diff(all_ids):+.3f}  95% CI [{dlo:+.3f}, {dhi:+.3f}]  "
              f"ref-only correct {b}, model-only correct {c}, McNemar p {mcnemar(b, c):.2g}")


if __name__ == "__main__":
    main()