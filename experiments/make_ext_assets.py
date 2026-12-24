"""Build the LaTeX tables and Figure for the composite / robust-design extension from results/*.csv."""
import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, os
OUT = "paper" if os.path.isdir("paper") else "results/assets"
os.makedirs(f"{OUT}/tables", exist_ok=True); os.makedirs(f"{OUT}/figures", exist_ok=True)
R = lambda n: pd.read_csv(f"results/{n}.csv")
cap, rec, ref, sim, comp, pop, few, pair = [R(n) for n in ("e14_cap", "e14_recovery", "e14_reference", "e15_simulate", "e16_composite_freq", "e15_population", "e16b_fewtarget_control", "e15_paired")]
SG = (0.0, 0.25, 0.5, 1.0)
def write(name, lines): open(f"{OUT}/tables/{name}.tex", "w").write("\n".join(lines) + "\n")
def tab(name, caption, label, cols, head, rows, small="\\small"):
    write(name, ["\\begin{table}[t]", f"\\caption{{{caption}}}\\label{{{label}}}", f"\\centering{small}", f"\\begin{{tabular}}{{{cols}}}", "\\toprule", head, "\\midrule", *rows, "\\bottomrule", "\\end{tabular}", "\\end{table}"])

rows = []
for (m, n) in [(3, 4), (3, 5), (4, 5), (5, 8), (7, 8)]:
    g = cap[(cap.m1 == m) & (cap.m2 == n)]; r = g.loc[g.beta_deg.idxmax()]
    rows.append(f"{m} + {n} & {np.lcm(m, n)} & {r.beta_deg:.2f} & {r.rot_margin:.4f} & {r.refl_margin:.4f} & {r.cap:.4f}\\\\")
for name, lab in (("irregular 8", "Irregular eight (single)"), ("skew 0.3", "Skewed eight, $\\varepsilon=0.3$")):
    r = ref[ref.design == name].iloc[0]; rows.append(f"{lab} & -- & -- & {r.rot_margin:.4f} & {r.refl_margin:.4f} & --\\\\")
tab("composite_margins", "Global margins of two-context designs with equal time in each context: smallest joint $H^2$ to an image under a rotation beyond the recovery tolerance (\\degr{12.2}) and under any reflection, by quadrature. $\\beta$ is the offset of the second layout, $180^\\circ/(2L)$ with $L=\\mathrm{lcm}(m_1,m_2)$; the cap is the bound of Proposition~\\ref{prop:context}.",
    "tab:composite", "lccccc", "Design & $L$ & $\\beta$ ($^\\circ$) & Rotation margin & Reflection margin & Cap\\\\", rows)

order = ["regular 3 alone", "regular 4 alone", "regular 5 alone", "regular 8 alone", "3+4 joint", "3+4 context unknown", "4+5 joint", "5+8 joint", "4+8 joint", "irregular 8 (single layout)"]
lab = {"3+4 joint": "3 + 4, context known", "3+4 context unknown": "3 + 4, context unknown", "4+5 joint": "4 + 5", "5+8 joint": "5 + 8", "4+8 joint": "4 + 8 (shares $C_4$)", "irregular 8 (single layout)": "Irregular eight (single)"}
rows = [f"{lab.get(c, c.replace(' alone', ' alone').capitalize())} & " + " & ".join(f"{rec[(rec.condition == c) & (rec.n == n)].recovered.iloc[0]:.2f}" for n in (100, 200, 400, 800, 1600)) + "\\\\" for c in order]
tab("composite_recovery", "Fraction of random maps $Q\\in O(2)$ recovered without labels for one and two contexts (200 trials per cell; $n$ is the total over contexts).", "tab:comprec", "lccccc", "Design & $n=100$ & 200 & 400 & 800 & 1600\\\\", rows)

def cell(df, key, val, s):
    r = df[(df[key] == val) & (df.sigma == s)].iloc[0]
    return f"{r['mean']:.2f}" if s == 0 else f"{r['mean']:.2f} [{r.ci_lo:.2f}, {r.ci_hi:.2f}]"
names = [("regular", "Regular eight"), ("irregular (paper)", "Irregular eight"), ("optimized: nominal H2min", "Optimized, nominal margin"), ("optimized: worst-case H2min", "Optimized, worst-case margin"), ("optimized: mismatch margin", "Optimized, mismatch margin")]
rows = [f"{l} & " + " & ".join(cell(sim, "design", k, s) for s in SG) + "\\\\" for k, l in names]
rows.append("\\midrule")
rows += [f"Two contexts, {k.replace('+', ' + ')} & " + " & ".join(cell(comp, "design", k, s) for s in SG) + "\\\\" for k in ("3+4", "4+5")]
tab("robust", "Recovery when the user's visit frequencies change by lognormal factors of scale $\\sigma$ and the decoder keeps the nominal density ($n=400$; 20 draws of 20 trials; 95\\% bootstrap intervals over draws). Eight-target rows share their draws. In the two-context rows frequencies change within each context and the time per context stays fixed.", "tab:robust", "lcccc", "Design & $\\sigma=0$ & 0.25 & 0.5 & 1.0\\\\", rows, "\\footnotesize\\setlength{\\tabcolsep}{3pt}")

rnd = pop[pop.design.str.startswith("random")]
rows = [f"{l} & {pop[pop.design == k].H2min_nominal.iloc[0]:.3f} & " + " & ".join(f"{pop[(pop.design == k) & (pop.sigma == s)].frac_recoverable.iloc[0]:.2f}" for s in SG[1:]) + "\\\\" for k, l in names]
rows.append("30 random layouts, median [range] & -- & " + " & ".join(f"{v.median():.2f} [{v.min():.2f}, {v.max():.2f}]" for v in (rnd[rnd.sigma == s].frac_recoverable for s in SG[1:])) + "\\\\")
tab("population", "Large-sample criterion on 100 held-out frequency draws per $\\sigma$: fraction of draws for which the quasi-maximum-likelihood estimate is within tolerance. All layouts meet the target-confusion budget of the irregular layout.", "tab:S18", "lcccc", "Eight-target layout & Nominal margin & $\\sigma=0.25$ & 0.5 & 1.0\\\\", rows, "\\footnotesize")

rows = []
for m in (3, 4, 5):
    for ls in (5, 1, 2):
        g = few[(few.m == m) & (few.layout_seed == ls)]
        rows.append(f"{m} & {g.angles_deg.iloc[0].replace(' ', ', ')} & " + " & ".join(f"{g[g.sigma == s]['mean'].iloc[0]:.2f}" for s in SG) + "\\\\")
tab("fewtarget", "Control for Table~\\ref{tab:robust}: single irregular layouts with few targets under the same kind of frequency change ($n=400$; 20 draws of 20 trials, 100 trials at $\\sigma=0$).", "tab:S19", "clcccc", "$m$ & Target angles ($^\\circ$) & $\\sigma=0$ & 0.25 & 0.5 & 1.0\\\\", rows, "\\footnotesize")

plt.rcParams.update({"font.family": "serif", "font.size": 9, "mathtext.fontset": "stix"})
fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.7))
for c, l, mk in [("3+4 joint", "3 + 4", "o"), ("4+5 joint", "4 + 5", "s"), ("5+8 joint", "5 + 8", "^"), ("4+8 joint", "4 + 8", "v"), ("regular 8 alone", "regular 8", "x")]:
    g = rec[rec.condition == c]; ax[0].plot(g.n, g.recovered, marker=mk, ms=4, label=l)
ax[0].set_xscale("log"); ax[0].set_xticks([100, 200, 400, 800, 1600], ["100", "200", "400", "800", "1600"]); ax[0].minorticks_off()
ax[0].set_xlabel("unlabeled samples $n$"); ax[0].set_ylabel("fraction recovered"); ax[0].set_title("(a)")
for df, k, l, mk in [(comp, "3+4", "3 + 4", "o"), (comp, "4+5", "4 + 5", "s"), (sim, "irregular (paper)", "irregular 8", "D"), (sim, "optimized: mismatch margin", "optimized 8", "P")]:
    g = df[df.design == k]; ax[1].plot(g.sigma, g["mean"], marker=mk, ms=4, label=l)
ax[1].set_xlabel(r"frequency change $\sigma$"); ax[1].set_title("(b)")
for a in ax: a.set_ylim(-0.03, 1.05); a.legend(fontsize=7, frameon=False); a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(f"{OUT}/figures/fig3_composite.pdf")

e = R("e17_test")
labels = [("regular 3+4", "Alternating regular 3 + 4"), ("alt-irregular, best of 30", "Alternating irregular, best of 30"), ("alt-irregular, median", "Alternating irregular, median"),
          ("single-skewed, best of 30", "One skewed layout, best of 30"), ("single-skewed, median", "One skewed layout, median")]
rows = [f"{l} & " + " & ".join(cell(e, "design", k, s) for s in SG) + "\\\\" for k, l in labels]
tab("matched", "Designs with the same nominal target entropy of 1.79 bits (the entropy of target selection given the context, averaged over equally timed contexts), under the protocol of Table~\\ref{tab:robust} with 40 fresh draws of 20 trials (200 trials at $\\sigma=0$). Each control family has 30 random four- or three-plus-four-target layouts (target gap at least \\degr{45}, target error at most 1\\%), ranked by the average recovered fraction over $\\sigma\\in\\{0,0.25,0.5,1\\}$ on separate selection draws (100 trials at $\\sigma=0$, 10 draws of 20 trials otherwise); the best and the middle-ranked layout were then scored.", "tab:matched", "lcccc", "Design & $\\sigma=0$ & 0.25 & 0.5 & 1.0\\\\", rows, "\\footnotesize\\setlength{\\tabcolsep}{3pt}")
