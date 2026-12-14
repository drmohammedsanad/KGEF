"""Write the P2 LaTeX tables and figure straight from analysis/out/p2_*.csv
and data_lod/ml_wikidata.csv, so no number is typed by hand."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
MS = os.path.join(os.environ.get("PAPER_DIR", os.path.join(ROOT, "paper")))
TAB = os.path.join(MS, "tables")
FIG = os.path.join(MS, "figures")
NAMES = {"count": "Count", "idf": "IDF", "rating": "Rating", "random": "Random fact", "grounded": "Grounded"}
ORDER = ["count", "idf", "rating", "random", "grounded"]
PROPS = {"director": "Director (P57)", "cast": "Cast member (P161)", "genre": "Genre (P136)",
         "screenwriter": "Screenwriter (P58)", "composer": "Composer (P86)",
         "company": "Production company (P272)", "country": "Country of origin (P495)",
         "subject": "Main subject (P921)", "based_on": "Based on (P144)"}


def pm(m, s, d=3):
    return f"{m:.{d}f} $\\pm$ {s:.{d}f}"


def p_fmt(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def lod_table():
    d = pd.read_csv(os.path.join(ROOT, "data_lod", "ml_wikidata.csv"), dtype=str)
    d = d[d.prop != "_batch_done"].drop_duplicates(["ml_id", "prop", "value_qid"])
    g = d.groupby("prop").agg(films=("ml_id", "nunique"), facts=("value_qid", "size"),
                              values=("value_qid", "nunique"))
    vc = d.groupby(["prop", "value_qid"]).ml_id.nunique()
    g["shared"] = vc[vc >= 2].groupby("prop").size()
    rows = [f"{PROPS[p]} & {r.films:,} & {r.facts:,} & {r["values"]:,} & {int(r.shared):,} \\\\"
            for p, r in g.loc[list(PROPS)].iterrows()]
    tex = ("\\begin{table}[t]\\centering\\small\n\\caption{Wikidata facts retrieved for the 1{,}713 linked "
           "MovieLens-1M films. \\emph{Shared values} are values held by at least two films; only these can "
           "link a recommended film to a liked one.}\\label{tab:lod}\n"
           "\\begin{tabular}{lrrrr}\\toprule\nProperty & Films & Facts & Distinct values & Shared values\\\\\\midrule\n"
           + "\n".join(rows).replace(",", "{,}") +
           f"\n\\midrule All & {d.ml_id.nunique():,} & {len(d):,} & & \\\\\n".replace(",", "{,}") +
           "\\bottomrule\\end{tabular}\\end{table}\n")
    open(os.path.join(TAB, "lod_stats.tex"), "w").write(tex)


def main_table():
    s = pd.read_csv(os.path.join(OUT, "p2_summary.csv"), header=[0, 1], index_col=[0, 1])
    cov = pd.read_csv(os.path.join(OUT, "p2_coverage.csv")).groupby("model")
    lines = []
    for mdl, lab in [("iALS", "iALS"), ("ALS", "Biased ALS")]:
        c = cov.get_group(mdl)
        lines.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{lab}}}: covered pairs "
                     f"{100 * c.covered.mean():.1f}\\% $\\pm$ {100 * c.covered.std():.1f}}}\\\\")
        for e in ORDER:
            r = s.loc[(mdl, e)]
            lines.append(f"{NAMES[e]} & {r[('size', 'mean')]:.1f} & {pm(100 * r[('necessity', 'mean')], 100 * r[('necessity', 'std')], 2)} & "
                         f"{pm(r[('rel_drop', 'mean')], r[('rel_drop', 'std')])} & "
                         f"{pm(r[('rel_excess', 'mean')], r[('rel_excess', 'std')])} & "
                         f"{pm(r[('support_share', 'mean')], r[('support_share', 'std')])} & "
                         f"{100 * r[('agree_grounded', 'mean')]:.1f}\\\\")
        lines.append("\\midrule")
    lines = lines[:-1]
    tex = ("\\begin{table}[t]\\centering\\small\\setlength{\\tabcolsep}{4pt}\n"
           "\\caption{Faithfulness of the property chosen by each rule, over covered pairs (mean $\\pm$ standard "
           "deviation over five seeds). $|S_f|$: liked items carrying the fact; necessity: \\% of pairs where deleting "
           "$S_f$ removes the target from the top-10; $\\Delta_{\\mathrm{rel}}$: share of the margin removed; $E$: excess "
           "of $\\Delta_{\\mathrm{rel}}$ over an equally large random set of liked items; support: share of the positive "
           "single-item support carried by $S_f$; agree: \\% of pairs where the rule picks the grounded fact.}"
           "\\label{tab:main}\n\\resizebox{\\linewidth}{!}{\\begin{tabular}{lrrrrrr}\\toprule\n"
           "Rule & $|S_f|$ & Necessity (\\%) & $\\Delta_{\\mathrm{rel}}$ & $E$ & Support & Agree (\\%)\\\\\\midrule\n"
           + "\n".join(lines) + "\n\\bottomrule\\end{tabular}}\\end{table}\n")
    open(os.path.join(TAB, "main.tex"), "w").write(tex)


def tests_table():
    t = pd.read_csv(os.path.join(OUT, "p2_tests.csv"))
    lines = []
    for mdl in ["iALS", "ALS"]:
        for metric, lab in [("rel_drop", "$\\Delta_{\\mathrm{rel}}$ vs.\\ random fact"),
                            ("rel_excess", "$E$ vs.\\ 0")]:
            for _, r in t[(t.model == mdl) & (t.metric == metric)].iterrows():
                lines.append(f"{'iALS' if mdl == 'iALS' else 'Biased ALS'} & {lab} & {NAMES[r.expl]} & {r.n} & "
                             f"{r.mean_diff:+.3f} & {r.d_z:+.2f} & {p_fmt(r.p_holm)}\\\\")
        lines.append("\\midrule")
    tex = ("\\begin{table}[t]\\centering\\small\\setlength{\\tabcolsep}{4pt}\n"
           "\\caption{Paired tests over users (each user averaged over five seeds). Wilcoxon signed-rank, "
           "Holm-corrected within each model; $d_z$ is the mean paired difference divided by its standard deviation.}"
           "\\label{tab:tests}\n\\resizebox{\\linewidth}{!}{\\begin{tabular}{lllrrrr}\\toprule\n"
           "Model & Comparison & Rule & $n$ & Mean diff. & $d_z$ & $p_{\\mathrm{Holm}}$\\\\\\midrule\n"
           + "\n".join(lines[:-1]) + "\n\\bottomrule\\end{tabular}}\\end{table}\n")
    open(os.path.join(TAB, "tests.tex"), "w").write(tex)


def type_figure():
    ty = pd.read_csv(os.path.join(OUT, "p2_types.csv"), header=[0, 1], index_col=[0, 1])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, mdl, lab in zip(axes, ["iALS", "ALS"], ["iALS", "Biased ALS"]):
        d = ty.loc[mdl]
        d = d.sort_values(("drop_per_item", "mean"))
        y = np.arange(len(d))
        ax.barh(y, d[("drop_per_item", "mean")], xerr=d[("drop_per_item", "std")], color="#4C72B0")
        ax.set_yticks(y)
        ax.set_yticklabels([PROPS[i].split(" (")[0] for i in d.index], fontsize=8)
        ax.axvline(0, color="black", lw=0.6)
        ax.set_title(lab, fontsize=9)
        ax.set_xlabel("margin drop per deleted item", fontsize=8)
        ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "types.pdf"))


def size_figure():
    """Relative margin drop against the size of the deleted set: the cited
    fact's items vs. an equally large random set of liked items."""
    d = pd.read_csv(os.path.join(OUT, "p2_choices.csv"))
    d = d[d.expl.isin(["count", "idf", "rating", "random"])]
    d = d.drop_duplicates(["model", "seed", "user", "size", "rel_drop"])  # same fact picked by several rules
    d["rand"] = d.rel_drop - d.rel_excess
    bins = [0, 1, 2, 5, 10, 20, 50, 10 ** 6]
    labs = ["1", "2", "3-5", "6-10", "11-20", "21-50", ">50"]
    d["bin"] = pd.cut(d["size"], bins, labels=labs)
    # one point per user and bin (averaged over seeds), so error bars count users, not user-seed pairs
    d = d.groupby(["model", "user", "bin"], observed=True)[["rel_drop", "rand"]].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=False)
    for ax, mdl, lab in zip(axes, ["iALS", "ALS"], ["iALS", "Biased ALS"]):
        g = d[d.model == mdl].groupby("bin", observed=True)
        m = g[["rel_drop", "rand"]].mean()
        se = g[["rel_drop", "rand"]].sem()
        x = np.arange(len(m))
        ax.errorbar(x - 0.08, m.rel_drop, yerr=1.96 * se.rel_drop, fmt="o-", ms=3, label="items of cited fact")
        ax.errorbar(x + 0.08, m.rand, yerr=1.96 * se.rand, fmt="s--", ms=3, label="random liked items, same size")
        ax.set_xticks(x)
        ax.set_xticklabels(m.index, fontsize=7)
        ax.set_xlabel("$|S_f|$ (deleted items)", fontsize=8)
        ax.set_title(lab, fontsize=9)
        ax.tick_params(axis="y", labelsize=7)
    axes[0].set_ylabel("$\\Delta_{\\mathrm{rel}}$", fontsize=8)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "size.pdf"))
    cnt = d.groupby(["model", "bin"], observed=True).size().unstack()
    cnt.to_csv(os.path.join(OUT, "p2_size_bins.csv"))


if __name__ == "__main__":
    size_figure()
    os.makedirs(TAB, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    lod_table()
    main_table()
    tests_table()
    type_figure()
    print("tables and figure written to", MS)
