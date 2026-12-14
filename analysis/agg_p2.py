"""Aggregate P2 (faithfulness of LOD explanations). Per model: per-seed means
of each explainer's metrics, then mean Â± std over seeds; per-user paired tests
(pooled over seeds) of every heuristic against `random`; property-type table.
Writes analysis/out/p2_*.csv and prints a summary."""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rsbench.stats import holm  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
EXPL = ["count", "idf", "rating", "random", "grounded"]


def load(tag="p2"):
    recs = []
    for f in sorted(glob.glob(os.path.join(ROOT, "results", tag, "*.jsonl"))):
        model = os.path.basename(f).split("_")[0]
        for line in open(f):
            r = json.loads(line)
            r["model"] = model
            recs.append(r)
    return recs


def main(tag="p2"):
    os.makedirs(OUT, exist_ok=True)
    recs = load(tag)
    base = pd.DataFrame([{k: r[k] for k in ("model", "seed", "user", "target_head", "target_linked",
                                             "covered", "margin0", "n_liked", "n_candidates")
                          if k in r} for r in recs])
    cov = base.groupby(["model", "seed"]).agg(users=("user", "size"), covered=("covered", "mean"),
                                              target_linked=("target_linked", "mean"),
                                              target_head=("target_head", "mean"),
                                              n_cand=("n_candidates", "mean"))
    rows, types = [], []
    for r in recs:
        if not r.get("covered"):
            continue
        g = r["choice"]["grounded"]["feat"]
        for e in EXPL:
            c = r["choice"][e]
            rows.append({"model": r["model"], "seed": r["seed"], "user": r["user"], "expl": e,
                         "size": c["size"], "type": c["type"],
                         "drop": c["margin_drop"], "rel_drop": c["margin_drop"] / max(r["margin0"], 1e-9),
                         "necessity": c["necessity"], "support_share": c["support_share"],
                         "excess_vs_sizematched": c["margin_drop"] - c.get("sizematched_drop", np.nan),
                         "rel_excess": (c["margin_drop"] - c.get("sizematched_drop", np.nan)) / max(r["margin0"], 1e-9),
                         "large_set": int(c["size"] > 10),
                         "drop_per_item": c["margin_drop"] / c["size"], "agree_grounded": int(c["feat"] == g)})
        for t, d in r.get("by_type", {}).items():
            types.append({"model": r["model"], "seed": r["seed"], "type": t, "n": d["n"],
                          "drop_per_feat": d["drop"] / d["n"], "nec_rate": d["nec"] / d["n"],
                          "drop_per_item": d["drop"] / max(d["size"], 1)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, f"{tag}_choices.csv"), index=False)
    met = ["size", "drop", "rel_drop", "necessity", "support_share", "excess_vs_sizematched", "rel_excess",
           "large_set",
           "drop_per_item", "agree_grounded"]
    per_seed = df.groupby(["model", "expl", "seed"])[met].mean()
    summ = per_seed.groupby(["model", "expl"]).agg(["mean", "std"])
    tests = []
    for mdl, d in df.groupby("model"):
        ps, rs = [], []
        # (a) heuristic vs random feature on relative drop; (b) each feature's
        # deletion set vs an equally sized random set of liked items (excess = 0?)
        # seeds re-use the same users and ALS is near-deterministic, so average each
        # user over seeds first: the test unit is the user, not the (user, seed) pair
        piv = d.pivot_table(index="user", columns="expl", values="rel_drop", aggfunc="mean")
        for e in ["count", "idf", "rating", "grounded"]:
            x = piv[[e, "random"]].dropna()
            st = wilcoxon(x[e], x["random"])
            dz = (x[e] - x["random"]).mean() / (x[e] - x["random"]).std(ddof=1)
            rs.append({"model": mdl, "metric": "rel_drop", "expl": e, "vs": "random feature", "n": len(x),
                       "mean_diff": (x[e] - x["random"]).mean(), "d_z": dz, "wilcoxon_p": st.pvalue})
            ps.append(st.pvalue)
        for e in EXPL:
            x = d[d.expl == e].groupby("user").rel_excess.mean().dropna()
            st = wilcoxon(x)
            rs.append({"model": mdl, "metric": "rel_excess", "expl": e, "vs": "size-matched random items",
                       "n": len(x), "mean_diff": x.mean(), "d_z": x.mean() / x.std(ddof=1),
                       "wilcoxon_p": st.pvalue})
            ps.append(st.pvalue)
        for rr, ph in zip(rs, holm(ps)):
            rr["p_holm"] = ph
            tests.append(rr)
    T = pd.DataFrame(types)
    ty = T.groupby(["model", "type", "seed"])[["drop_per_feat", "nec_rate", "drop_per_item"]].mean() \
          .groupby(["model", "type"]).agg(["mean", "std"])
    ty["n_feats"] = T.groupby(["model", "type"]).n.sum()
    taus = pd.DataFrame([{"model": r["model"], "seed": r["seed"], "tau_count": r.get("tau_count"),
                          "tau_idf": r.get("tau_idf")} for r in recs if "tau_count" in r])
    tau = taus.groupby(["model", "seed"]).mean().groupby("model").agg(["mean", "std"])
    for name, obj in [("coverage", cov), ("summary", summ), ("tests", pd.DataFrame(tests)),
                      ("types", ty), ("tau", tau)]:
        obj.to_csv(os.path.join(OUT, f"{tag}_{name}.csv"))
    pd.set_option("display.width", 250)
    print(cov.groupby("model").mean().round(3))
    print(summ.xs("mean", axis=1, level=1).round(4))
    print(pd.DataFrame(tests).round(5).to_string())
    print(ty.round(4).to_string())
    print(tau.round(3))


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
