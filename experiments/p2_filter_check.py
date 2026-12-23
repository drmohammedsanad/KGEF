"""P2: run the verify-then-explain filter (rsbench/filter.py) on the audit users
and report how many covered users it passes.

It uses the same users, candidate facts and random seeds as
experiments/p2_grounded_null.py, so its pass share is the "Above 95%" column of the
grounded-null table. If results/p2/null_<model>_s<seed>.jsonl exists, the script
compares with it user by user: the exact drops of the chosen fact must agree to
rounding error; the null draws agree whenever both runs visit the candidate facts in
the same order (candidates are now visited in sorted order, so reruns are identical).

    python -m experiments.p2_filter_check --model iALS --k 128 --lam 100 --alpha 1
    python -m experiments.p2_filter_check --model ALS --k 128 --lam 30

Output: results/p2/filter_<model>_s<seed>.jsonl and a summary on stdout.
"""
import argparse
import json
import os
import time
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest

from rsbench import config as C
from rsbench.data import load_split
from rsbench.filter import verify_then_explain
from rsbench.metrics import eval_users
from experiments.p2_semantic_faithfulness import build, load_features, margin, solve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="iALS")
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--lam", type=float, default=100.0)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--users", type=int, default=600, help="audit sample size (the paper uses 600)")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many sampled users (smoke test)")
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--level", type=float, default=0.05)
    ap.add_argument("--N", type=int, default=10)
    a = ap.parse_args()
    hp = dict(k=a.k, lam=a.lam, alpha=a.alpha, iters=a.iters)
    sp = load_split("ml1m", 0)
    item_feats, _, _, _ = load_features(sp)
    tusers = eval_users(sp, sp.test, None)
    users = np.random.default_rng(11).choice(tusers, min(a.users, len(tusers)), replace=False)
    if a.limit:
        users = users[:a.limit]
    ref_path = os.path.join(C.RESULTS, "p2", f"null_{a.model}_s{a.seed}.jsonl")
    ref = {}
    if os.path.exists(ref_path):
        ref = {r["user"]: r for r in map(json.loads, open(ref_path))}
    os.makedirs(os.path.join(C.RESULTS, "p2"), exist_ok=True)
    out_path = os.path.join(C.RESULTS, "p2", f"filter_{a.model}_s{a.seed}.jsonl")
    fout = open(out_path, "w")
    m = build(a.model, hp, a.seed).fit(sp)
    n_rec, rows, diffs, ref_pass, t0 = 0, [], [], [], time.time()
    for n, u in enumerate(users):
        u = int(u)
        items, ratings = m.profile(u)
        items = np.asarray(items)
        ratings = np.asarray(ratings, float)
        seen = list(map(int, items))
        s = m.rank_scores(solve(m, items, ratings)[m.off:]).copy()
        s[seen] = -np.inf
        t = int(np.argmax(s))
        n_rec += 1
        liked = items[ratings >= 4]
        cand = defaultdict(list)
        for j in liked:
            # sorted: set order of strings changes between Python runs (hash seed)
            for f in sorted(item_feats.get(int(j), set()) & item_feats.get(t, set())):
                cand[f].append(int(j))
        res = verify_then_explain(m, items, ratings, t, cand, B=a.draws, a=a.level, N=a.N,
                                  rng=np.random.default_rng(7919 * a.seed + u))
        if res["fact"] is None:
            continue
        rows.append(res["shown"])
        fout.write(json.dumps({"user": u, "seed": a.seed, "target": t, "fact": res["fact"], "shown": res["shown"],
                               "drop": res["drop"], "threshold": res["threshold"],
                               "percentile": res["percentile"], "null_max": res["null_max"]}) + "\n")
        if u in ref:
            r = ref[u]
            diffs.append((abs(res["drop"] - r["grounded_rel"]),
                          bool(np.allclose(res["null_max"], r["null_max_rel"], atol=1e-9))))
            ref_pass.append(r["grounded_rel"] > np.quantile(r["null_max_rel"], 1 - a.level))
        if (n + 1) % 100 == 0:
            print(f"{a.model} [{n + 1}/{len(users)}] {time.time() - t0:.0f}s", flush=True)
    fout.close()
    k = int(np.sum(rows))
    print(f"{a.model} seed {a.seed}: {len(rows)} covered users of {n_rec}; filter shows an explanation for "
          f"{k} ({100 * k / max(len(rows), 1):.1f}% of covered, {100 * k / max(n_rec, 1):.1f}% of all "
          f"recommendations); binomial p vs {a.level:g} = "
          f"{binomtest(k, len(rows), a.level, alternative='greater').pvalue:.3g}" if rows else "no covered users")
    if diffs:
        print(f"compared with {os.path.basename(ref_path)} on {len(diffs)} users: max abs difference of the "
              f"chosen fact's drop {max(d for d, _ in diffs):.2e}; identical null draws for "
              f"{sum(s for _, s in diffs)} users; pass share there {100 * np.mean(ref_pass):.1f}%, "
              f"here {100 * k / max(len(rows), 1):.1f}%")


if __name__ == "__main__":
    main()
