"""P2 supplementary control for the grounded rule.

The grounded rule picks, among the candidate facts C, the one with the largest
exact margin drop. Picking a maximum is itself an advantage: even if facts
carried no information beyond the size of S_f, the best of |C| sets would beat
one random set of the same size. The fair null for the grounded rule is
therefore the maximum over |C| random liked-item sets with the same sizes as the
candidate sets. This script computes that null (R draws per user) for one
seed and writes, per covered user, the grounded drop and the null maxima.

Output: results/p2/null_<model>_s<seed>.jsonl
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np

from rsbench import config as C
from rsbench.data import load_split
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
    ap.add_argument("--users", type=int, default=600)
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--N", type=int, default=10)
    a = ap.parse_args()
    hp = dict(k=a.k, lam=a.lam, alpha=a.alpha, iters=a.iters)
    sp = load_split("ml1m", 0)
    item_feats, _, _, _ = load_features(sp)
    tusers = eval_users(sp, sp.test, None)
    users = np.random.default_rng(11).choice(tusers, min(a.users, len(tusers)), replace=False)
    path = os.path.join(C.RESULTS, "p2", f"null_{a.model}_s{a.seed}.jsonl")
    done = {json.loads(l)["user"] for l in open(path)} if os.path.exists(path) else set()
    fout = open(path, "a")
    m = build(a.model, hp, a.seed).fit(sp)
    for n, u in enumerate(users):
        u = int(u)
        if u in done:
            continue
        items, ratings = m.profile(u)
        items = np.asarray(items)
        ratings = np.asarray(ratings, float)
        seen = list(map(int, items))
        th0 = solve(m, items, ratings)
        s = m.rank_scores(th0[m.off:]).copy()
        s[seen] = -np.inf
        t = int(np.argmax(s))
        mg0 = margin(m, th0, m.off, t, seen, a.N)
        liked = items[ratings >= 4]
        cand = defaultdict(list)
        for j in liked:
            # sorted: set order of strings changes between Python runs (hash seed)
            for f in sorted(item_feats.get(int(j), set()) & item_feats.get(t, set())):
                cand[f].append(int(j))
        sizes, drops = [], []
        for f, S in cand.items():
            keep = ~np.isin(items, S)
            if keep.sum() < 1:
                continue
            sizes.append(len(S))
            drops.append((mg0 - margin(m, solve(m, items[keep], ratings[keep]), m.off, t, seen, a.N)) / mg0)
        if not drops:
            continue
        rng = np.random.default_rng(7919 * a.seed + u)
        null_max = []
        for _ in range(a.draws):
            best = -np.inf
            for sz in sizes:
                pool = liked if len(liked) >= sz else items
                R = rng.choice(pool, sz, replace=False)
                keep = ~np.isin(items, R)
                if keep.sum() < 1:
                    continue
                d = (mg0 - margin(m, solve(m, items[keep], ratings[keep]), m.off, t, seen, a.N)) / mg0
                best = max(best, d)
            null_max.append(best)
        fout.write(json.dumps({"user": u, "seed": a.seed, "n_cand": len(drops), "grounded_rel": max(drops),
                               "null_max_rel": null_max}) + "\n")
        fout.flush()
        if (n + 1) % 100 == 0:
            print(f"{a.model} [{n + 1}/{len(users)}]", flush=True)


if __name__ == "__main__":
    main()
