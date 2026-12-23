"""P2: are Linked-Open-Data ("semantic") explanations of a collaborative
filtering recommendation faithful to the model they explain?

A semantic explanation for (u, t) names a LOD feature f of t (director, cast
member, genre, screenwriter, composer, company, country, subject, source work)
and justifies t through S_f, the user's liked items (rating >= 4) that share f:
"recommended because you liked other films directed by X".

Explainers (choose f among the features t shares with the user's liked items)
  count      most shared items |S_f|                (thesis ASEMF/SemEMF style)
  idf        |S_f| * idf(f)                          (informative features)
  rating     sum of the user's ratings over S_f
  random     a random shared feature
  grounded   (proposed) the feature whose item set carries the largest exact
             support for t: the drop in t's score margin when S_f is deleted
             from u's profile and u is re-solved (exact ridge fold-in)

Faithfulness of the chosen f (exact, per model)
  necessity     deleting S_f pushes t out of the top-N
  margin_drop   score drop of t when S_f is deleted
  support_share share of the total positive single-item support carried by S_f
  efficiency    margin_drop / |S_f|
  size-matched  same number of random liked items, for reference
Also: coverage (share of (u,t) with any shared feature) and agreement of each
heuristic with the grounded choice.

Output: results/p2/<model>_s<seed>.jsonl, one record per user.
"""
import argparse
import json
import os
import time
from collections import defaultdict

import numpy as np
import pandas as pd

from rsbench import config as C
from rsbench.als import BiasedALS, ImplicitALS
from rsbench.cf import FoldInState, rank_of
from rsbench.data import load_split
from rsbench.metrics import eval_users

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOD = os.path.join(ROOT, "data_lod", "ml_wikidata.csv")


def build(model, hp, seed):
    if model == "ALS":
        return BiasedALS(k=hp["k"], lam=hp["lam"], iters=hp["iters"], seed=seed)
    return ImplicitALS(k=hp["k"], lam=hp["lam"], alpha=hp["alpha"], iters=hp["iters"], seed=seed)


def load_features(sp, min_items=2):
    df = pd.read_csv(LOD, dtype=str)
    df = df[df.prop != "_batch_done"].dropna(subset=["ml_id", "value_qid"])
    df = df.drop_duplicates(["ml_id", "prop", "value_qid"])
    idx = {str(r): k for k, r in enumerate(sp.raw_item_ids)}
    df["item"] = df.ml_id.map(idx)
    df = df.dropna(subset=["item"])
    df["item"] = df.item.astype(int)
    df["feat"] = df.prop + ":" + df.value_qid
    cnt = df.groupby("feat").item.nunique()
    df = df[df.feat.isin(cnt[cnt >= min_items].index)]
    item_feats = defaultdict(set)
    for it, f in zip(df.item, df.feat):
        item_feats[it].add(f)
    labels = dict(zip(df.feat, df.value_label))
    n_items_linked = df.item.nunique()
    idf = {f: float(np.log(n_items_linked / c)) for f, c in df.groupby("feat").item.nunique().items()}
    return item_feats, labels, idf, n_items_linked


def margin(m, theta, off, t, seen, N):
    """score of t minus the N-th best other unseen item (>0: t in the top-N)."""
    s = m.rank_scores(theta[off:]).copy()
    s[seen] = -np.inf
    st = s[t]
    s[t] = -np.inf
    nth = np.partition(-s, N - 1)[N - 1]
    return float(st + nth)


def solve(m, items, ratings):
    A, rhs, _, _, _ = m.foldin_system(items, ratings)
    return np.linalg.solve(A, rhs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="iALS")
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--lam", type=float, default=100.0)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--seeds", default="0-4")
    ap.add_argument("--users", type=int, default=600)
    ap.add_argument("--N", type=int, default=10)
    ap.add_argument("--tag", default="p2")
    a = ap.parse_args()
    hp = dict(k=a.k, lam=a.lam, alpha=a.alpha, iters=a.iters)
    out_dir = os.path.join(C.RESULTS, a.tag)
    os.makedirs(out_dir, exist_ok=True)
    sp = load_split("ml1m", 0)
    item_feats, labels, idf, n_linked = load_features(sp)
    print("items with LOD features:", len(item_feats), "of", sp.n_items, flush=True)
    tusers = eval_users(sp, sp.test, None)
    users = np.random.default_rng(11).choice(tusers, min(a.users, len(tusers)), replace=False)
    lo, _, hi = a.seeds.partition("-")
    seeds = list(range(int(lo), int(hi) + 1)) if hi else [int(x) for x in a.seeds.split(",")]
    for seed in seeds:
        path = os.path.join(out_dir, f"{a.model}_k{a.k}_l{a.lam:g}_s{seed}.jsonl")
        if os.path.exists(path) and sum(1 for _ in open(path)) >= len(users):
            continue
        done = {json.loads(l)["user"] for l in open(path)} if os.path.exists(path) else set()
        fout = open(path, "a")
        m = build(a.model, hp, seed).fit(sp)
        for n, u in enumerate(users):
            u = int(u)
            if u in done:
                continue
            t0 = time.time()
            items, ratings = m.profile(u)
            items = np.asarray(items); ratings = np.asarray(ratings, float)
            seen = list(map(int, items))
            th0 = solve(m, items, ratings)
            s = m.rank_scores(th0[m.off:]).copy(); s[seen] = -np.inf
            t = int(np.argmax(s))
            mg0 = margin(m, th0, m.off, t, seen, a.N)
            liked = items[ratings >= 4]
            rec = {"user": u, "seed": seed, "target": t, "target_head": int(sp.item_group[t]),
                   "n_items": int(len(items)), "n_liked": int(len(liked)),
                   "target_linked": int(t in item_feats), "margin0": mg0}
            # exact single-item support (LOO) for all profile items
            st = FoldInState(m, items, ratings)
            th = st.loo_thetas(list(st.items))
            sup = -((th[:, st.off:] - st.p[None, :]) @ m.Q[t] + (0 if m.off == 0 else 0))
            sup = dict(zip(st.items, sup))
            pos_total = sum(v for v in sup.values() if v > 0)
            # candidate features: features of t shared with liked items
            cand = defaultdict(list)
            for j in liked:
                for f in item_feats.get(int(j), set()) & item_feats.get(t, set()):
                    cand[f].append(int(j))
            rec["n_candidates"] = len(cand)
            if not cand:
                rec["covered"] = 0
                fout.write(json.dumps(rec) + "\n"); fout.flush()
                continue
            rec["covered"] = 1
            feats = sorted(cand)
            evals = {}
            for f in feats:
                S = cand[f]
                keep = ~np.isin(items, S)
                if keep.sum() < 1:
                    continue
                th1 = solve(m, items[keep], ratings[keep])
                mg1 = margin(m, th1, m.off, t, seen, a.N)
                evals[f] = {"size": len(S), "type": f.split(":")[0], "margin_drop": mg0 - mg1,
                            "necessity": int(mg1 < 0),
                            "rank_after": rank_of(m, th1[m.off:], seen, t),
                            "support_share": float(sum(max(sup[j], 0) for j in S) / max(pos_total, 1e-12)),
                            "ratingsum": float(sum(ratings[items == j][0] for j in S))}
            if not evals:
                rec["covered"] = 0
                fout.write(json.dumps(rec) + "\n"); fout.flush()
                continue
            F = list(evals)
            rng = np.random.default_rng(1000 * seed + u)
            choice = {
                "count": max(F, key=lambda f: (evals[f]["size"], idf.get(f, 0))),
                "idf": max(F, key=lambda f: evals[f]["size"] * idf.get(f, 0)),
                "rating": max(F, key=lambda f: evals[f]["ratingsum"]),
                "random": F[int(rng.integers(len(F)))],
                "grounded": max(F, key=lambda f: evals[f]["margin_drop"]),
            }
            rec["choice"] = {k: {"feat": f, "label": labels.get(f, f), **evals[f]} for k, f in choice.items()}
            # size-matched random liked items for each chosen feature
            for k, f in choice.items():
                sz = evals[f]["size"]
                pool = liked if len(liked) >= sz else items
                R = rng.choice(pool, sz, replace=False)
                keep = ~np.isin(items, R)
                if keep.sum() >= 1:
                    th1 = solve(m, items[keep], ratings[keep])
                    rec["choice"][k]["sizematched_drop"] = mg0 - margin(m, th1, m.off, t, seen, a.N)
            # per-type summary of all candidate features
            rec["by_type"] = {}
            for f, ev in evals.items():
                d = rec["by_type"].setdefault(ev["type"], {"n": 0, "drop": 0.0, "nec": 0, "size": 0})
                d["n"] += 1; d["drop"] += ev["margin_drop"]; d["nec"] += ev["necessity"]; d["size"] += ev["size"]
            # rank agreement between heuristic scores and exact drop over candidate features
            if len(F) >= 3:
                from scipy.stats import kendalltau
                exact = [evals[f]["margin_drop"] for f in F]
                rec["tau_count"] = float(kendalltau([evals[f]["size"] for f in F], exact).statistic)
                rec["tau_idf"] = float(kendalltau([evals[f]["size"] * idf.get(f, 0) for f in F], exact).statistic)
            rec["secs"] = round(time.time() - t0, 2)
            fout.write(json.dumps(rec) + "\n"); fout.flush()
            if (n + 1) % 50 == 0:
                print(f"seed {seed} [{n + 1}/{len(users)}]", flush=True)


if __name__ == "__main__":
    main()
