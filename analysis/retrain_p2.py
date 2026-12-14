"""P2 robustness: does exact fold-in agree with full retraining?

Reads results/p2/retrain_<model>_s0.jsonl (experiments/p2_retrain_check.py):
for each sampled user, the count-rule explanation set S and a size-matched
random liked set R are removed (a) by ridge fold-in of the user's factors with
the item factors fixed and (b) by retraining the whole model from the same
seed. Reports the correlation of the relative margin drop between (a) and (b),
agreement on necessity (target leaves the top-N), and whether the count-minus-
random difference keeps its sign. Writes analysis/out/p2_retrain.csv and
tables/retrain.tex in the P2 manuscript.
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
MS = os.path.join(os.environ.get("PAPER_DIR", os.path.join(ROOT, "paper")), "tables")
MNAME = {"iALS": "iALS", "ALS": "Biased ALS"}


def main():
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, "results", "p2", "retrain_*_s0.jsonl"))):
        model = os.path.basename(f).split("_")[1]
        for line in open(f):
            r = json.loads(line)
            for s in ("count", "random"):
                rows.append({"model": model, "user": r["user"], "set": s, "size": r["size"],
                             "fold_rel": r[s]["foldin_rel"], "re_rel": r[s]["retrain_rel"],
                             "fold_nec": r[s]["foldin_nec"], "re_nec": r[s]["retrain_nec"]})
    df = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, "p2_retrain_raw.csv"), index=False)
    res = []
    for m, d in df.groupby("model", sort=False):
        r_p = stats.pearsonr(d.fold_rel, d.re_rel)[0]
        r_s = stats.spearmanr(d.fold_rel, d.re_rel)[0]
        mae = (d.fold_rel - d.re_rel).abs().mean()
        nec_agree = (d.fold_nec == d.re_nec).mean()
        w = d.pivot(index="user", columns="set", values=["fold_rel", "re_rel"])
        dfold = w["fold_rel"]["count"] - w["fold_rel"]["random"]
        dre = w["re_rel"]["count"] - w["re_rel"]["random"]
        same_sign = (np.sign(dfold) == np.sign(dre)).mean()
        p_fold = stats.wilcoxon(dfold).pvalue if len(dfold) > 5 else np.nan
        p_re = stats.wilcoxon(dre).pvalue if len(dre) > 5 else np.nan
        res.append({"model": m, "users": d.user.nunique(), "pearson": r_p, "spearman": r_s, "mae": mae,
                    "nec_agree": nec_agree, "nec_fold": d.fold_nec.mean(), "nec_re": d.re_nec.mean(),
                    "diff_fold": dfold.mean(), "diff_re": dre.mean(), "p_fold": p_fold, "p_re": p_re,
                    "same_sign": same_sign})
    R = pd.DataFrame(res)
    R.to_csv(os.path.join(OUT, "p2_retrain.csv"), index=False)
    pt = lambda p: "--" if not np.isfinite(p) else ("$<$0.001" if p < 0.001 else f"{p:.3f}")  # noqa: E731
    lines = [r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{3pt}",
             r"\caption{Fold-in against full retraining (seed 0) for the count-rule explanation and a size-matched "
             r"random liked set. $r$: Pearson correlation of $\Delta_{\mathrm{rel}}$ over both sets; MAE: mean "
             r"absolute difference; agree: share of removals with the same necessity outcome; count$-$random: mean "
             r"paired difference in $\Delta_{\mathrm{rel}}$ ($p$: Wilcoxon).}\label{tab:retrain}",
             r"\resizebox{\linewidth}{!}{\begin{tabular}{lrrrrrrrr}\toprule",
             r"Model & Users & $r$ & MAE & Agree & \multicolumn{2}{c}{Count$-$random (fold-in)} & "
             r"\multicolumn{2}{c}{Count$-$random (retrain)}\\",
             r" & & & & & Diff. & $p$ & Diff. & $p$\\\midrule"]
    for _, r in R.iterrows():
        lines.append(f"{MNAME.get(r.model, r.model)} & {r.users} & {r.pearson:.3f} & {r.mae:.3f} & "
                     f"{r.nec_agree:.2f} & {r.diff_fold:+.3f} & {pt(r.p_fold)} & {r.diff_re:+.3f} & {pt(r.p_re)}\\\\")
    lines.append(r"\bottomrule\end{tabular}}\end{table}")
    with open(os.path.join(MS, "retrain.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    pd.set_option("display.width", 200)
    print(R.round(4).to_string())


if __name__ == "__main__":
    main()
