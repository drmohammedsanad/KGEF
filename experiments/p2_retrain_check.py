"""P2 validity check: does the fixed-Q fold-in counterfactual agree with full retraining?

For a sample of covered users (seed 0), take the set S cited by the count rule and
a random set R of liked items with the same size. For each set, retrain the whole
model from the same initialisation on the training data without (u, S) or (u, R),
and compute the relative margin drop of the original target under the retrained
model. Compare with the fold-in values.

Output: results/p2/retrain_<model>_s0.jsonl
"""
import argparse
import copy
import json
import os
import time
from collections import defaultdict

import numpy as np

from rsbench import config as C
from rsbench.data import load_split
from rsbench.metrics import eval_users
from experiments.p2_semantic_faithfulness import build, load_features, margin, solve


def margin_scores(s, t, seen, N):
    s = s.copy()
    s[seen] = -np.inf
    st = s[t]
    s[t] = -np.inf
    return float(st + np.partition(-s, N - 1)[N - 1])


def without(sp, u, S):
    s = copy.copy(sp)
    tr = sp.train
    drop = (tr[:, 0].astype(int) == u) & np.isin(tr[:, 1].astype(int), S)
    s.train = tr[~drop]
    for attr in ("_tcsr",):
        if hasattr(s, attr):
            delattr(s, attr)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="iALS")
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--lam", type=float, default=100.0)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--users", type=int, default=25)
    ap.add_argument("--N", type=int, default=10)
    a = ap.parse_args()
    hp = dict(k=a.k, lam=a.lam, alpha=a.alpha, iters=a.iters)
    sp = load_split("ml1m", 0)
    item_feats, _, _, _ = load_features(sp)
    tusers = eval_users(sp, sp.test, None)
    users = np.random.default_rng(11).choice(tusers, 600, replace=False)   # same sample as the audit
    path = os.path.join(C.RESULTS, "p2", f"retrain_{a.model}_s0.jsonl")
    done = {json.loads(l)["user"] for l in open(path)} if os.path.exists(path) else set()
    fout = open(path, "a")
    m = build(a.model, hp, 0).fit(sp)
    kw = {"mu": m.mu} if a.model == "ALS" else {}
    n_ok = len(done)
    for u in users:
        if n_ok >= a.users:
            break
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
            for f in item_feats.get(int(j), set()) & item_feats.get(t, set()):
                cand[f].append(int(j))
        if not cand:
            continue
        S = max(cand.values(), key=len)           # count rule
        if len(S) >= len(items):
            continue
        rng = np.random.default_rng(u)
        pool = liked if len(liked) >= len(S) else items
        R = [int(x) for x in rng.choice(pool, len(S), replace=False)]
        t0 = time.time()
        # retrained model, full data (same init) gives the reference margin under retraining
        s_full = m.rank_scores(m.P[u]) if a.model != "ALS" else m.rank_scores(m.P[u])
        mg_full = margin_scores(s_full, t, seen, a.N)
        rec = {"user": u, "target": t, "size": len(S), "n_items": len(items),
               "foldin_margin0": mg0, "trained_margin0": mg_full}
        for name, D in (("count", S), ("random", R)):
            keep = ~np.isin(items, D)
            mf = margin(m, solve(m, items[keep], ratings[keep]), m.off, t, seen, a.N)
            m2 = build(a.model, hp, 0).fit(without(sp, u, D), **kw)
            mr = margin_scores(m2.rank_scores(m2.P[u]), t, seen, a.N)
            rec[name] = {"foldin_rel": (mg0 - mf) / mg0, "foldin_nec": int(mf < 0),
                         "retrain_rel": (mg_full - mr) / mg_full, "retrain_nec": int(mr < 0)}
        rec["secs"] = round(time.time() - t0, 1)
        fout.write(json.dumps(rec) + "\n")
        fout.flush()
        n_ok += 1
        print(a.model, n_ok, u, len(S), {k: round(rec[k]["foldin_rel"], 3) for k in ("count", "random")},
              {k: round(rec[k]["retrain_rel"], 3) for k in ("count", "random")}, rec["secs"], flush=True)


if __name__ == "__main__":
    main()
