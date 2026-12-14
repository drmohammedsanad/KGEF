"""P2: grounded rule against the best-of-|C| size-matched null (seed 0).
Writes analysis/out/p2_null.csv and the manuscript table tables/null.tex."""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MS = os.path.join(os.environ.get("PAPER_DIR", os.path.join(ROOT, "paper")), "tables")
rows = []
for mdl, lab in [("iALS", "iALS"), ("ALS", "Biased ALS")]:
    p = os.path.join(ROOT, "results", "p2", f"null_{mdl}_s0.jsonl")
    if not os.path.exists(p):
        continue
    r = [json.loads(l) for l in open(p)]
    if not r:
        continue
    g = np.array([x["grounded_rel"] for x in r])
    nm = np.array([np.mean(x["null_max_rel"]) for x in r])
    d = g - nm
    above95 = np.array([x["grounded_rel"] > np.quantile(x["null_max_rel"], 0.95) for x in r])
    rows.append({"model": lab, "n": len(r), "draws": len(r[0]["null_max_rel"]),
                 "grounded": g.mean(), "null_max": nm.mean(), "diff": d.mean(),
                 "d_z": d.mean() / d.std(ddof=1), "wilcoxon_p": wilcoxon(d).pvalue,
                 "share_draws_beaten": float(np.mean([np.mean(np.array(x["null_max_rel"]) < x["grounded_rel"])
                                                      for x in r])),
                 "above95": above95.mean(),
                 "above95_binom_p": binomtest(int(above95.sum()), len(r), 0.05, alternative="greater").pvalue})
df = pd.DataFrame(rows)
df.to_csv(os.path.join(ROOT, "analysis", "out", "p2_null.csv"), index=False)
print(df.round(4).to_string())


def pf(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


lines = [f"{r.model} & {r.n} & {r.grounded:.3f} & {r.null_max:.3f} & {r['diff']:+.3f} & {r.d_z:+.2f} & {pf(r.wilcoxon_p)} & "
         f"{100 * r.above95:.1f} & {pf(r.above95_binom_p)}\\\\" for _, r in df.iterrows()]
tex = ("\\begin{table}[t]\\centering\\small\\setlength{\\tabcolsep}{3.5pt}\n"
       "\\caption{Grounded rule against the best-of-candidates null (seed 0). Null: for each user, the largest "
       "$\\Delta_{\\mathrm{rel}}$ over $|C|$ random sets of liked films with the same sizes as the candidate sets, "
       f"averaged over {int(df.draws.iloc[0])} draws. $p$: Wilcoxon signed-rank on the per-user difference. "
       "Above 95\\%: users whose grounded $\\Delta_{\\mathrm{rel}}$ exceeds the 95th percentile of their null draws "
       "(5\\% expected by chance; binomial test).}\\label{tab:null}\n"
       "\\begin{tabular}{lrrrrrrrr}\\toprule\n"
       "Model & $n$ & Grounded & Null & Diff. & $d_z$ & $p$ & Above 95\\% & $p_{\\mathrm{binom}}$\\\\\\midrule\n"
       + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
open(os.path.join(MS, "null.tex"), "w").write(tex)
