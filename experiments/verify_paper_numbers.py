#!/usr/bin/env python3
"""Recompute, from the shipped result files, the numbers quoted in the paper.

Run from the repository root:   python experiments/verify_paper_numbers.py
Prints one line per claim:  [section] claim | recomputed value.
Needs only numpy, pandas, scipy. Reads results/ (no raw data).
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
W = os.path.join(R, "wilson_baseline")
def P(tag, claim, val): print(f"[{tag:<9}] {claim:<66} | {val}")
def q(x): return f"{x.median():.2f} [{x.quantile(.25):.2f}, {x.quantile(.75):.2f}] n={len(x)}"
def frac(df, col, sup="suprecal_pearson_r"): return (df[col] / df[sup]).clip(lower=0)

# ------------------------------------------------------------------ simulations
e10 = pd.read_csv(f"{R}/e10_sweep.csv")
m = e10.dropna(subset=["n95_measured"])
inside = ((m.n95_measured >= m.n_necessary / 1.1) & (m.n95_measured <= m.n_sufficient * 1.1)).sum()
P("S1", "designs with n95 measured / inside Theorem-2 interval (+-10%)", f"{len(m)} / {inside}")
sk = m[m.kind == "skew"]
P("S1", "log-log slope of n95 vs H2min, skewed layouts (paper -0.96)",
  f"{np.polyfit(np.log(sk.H2_min), np.log(sk.n95_measured), 1)[0]:.2f}")
e2 = pd.read_csv(f"{R}/e2_layouts.csv")
for lay, x in e2[e2.n == 400].groupby("layout", sort=False):
    P("Table 1", f"n=400 recovery by m (3,4,6,8,12) for '{lay}'", ", ".join(f"{v:.3f}" for v in x.sort_values("m").success))
x = e2[(e2.n == 400) & (e2.layout == "regular uniform")].sort_values("m")
P("Table 1", "regular uniform: recovery / chance 1/(2m), m=3,4,6,8,12", ", ".join(f"{s/(1/(2*m)):.2f}" for s, m in zip(x.success, x.m)))
e3 = pd.read_csv(f"{R}/e3_sessions.csv")
for _, r in e3.iterrows():
    P("S6", f"{r.method[:44]} (labels/day={r.labels_per_day}): mean / median err / catastrophic",
      f"{r.mean_err:.3f} / {r.median_err:.3f} / {r['frac_catastrophic_gt_0.5']:.2f}")
e7 = pd.read_csv(f"{R}/e7_letters.csv")
P("S1/Sec4", "letters: n_necessary range / n_sufficient range / A_G range",
  f"{e7.n_necessary.min()}-{e7.n_necessary.max()} / {e7.n_sufficient.min()}-{e7.n_sufficient.max()} / {e7.A_G_nats.min():.2f}-{e7.A_G_nats.max():.2f}")
e8 = pd.read_csv(f"{R}/e8b_validate.csv")
g = e8[e8.design.str.startswith("golden")].reset_index(drop=True); o = e8[e8.design.str.startswith("optim")].reset_index(drop=True)
P("S4", "H2min ratio optimized/golden (4 budgets)", ", ".join(f"{a:.2f}" for a in (o.H2min_fresh_noisy / g.H2min_fresh_noisy)))
P("S4", "n_sufficient ratio optimized/golden (4 budgets)", ", ".join(f"{a:.2f}" for a in (o.n_sufficient / g.n_sufficient)))
e13 = pd.read_csv(f"{R}/e13_pricelaw.csv")
P("S2", "C8 ratio H2min/A_G at A_G=1e-4 (paper 0.574 vs 0.571)", f"{e13[(e13.group=='C8')].ratio_H2min_over_loss.iloc[0]:.4f}")
e5e = pd.read_csv(f"{R}/e5e_freqchange.csv")
P("S7(b)", "irregular geometry recovery at sigma=0.25 / 0.5 / 1.0",
  " / ".join(f"{v:.3f}" for v in e5e[e5e.design.str.startswith('Irregular')].iloc[1:]["mean"]))

# ------------------------------------------------------------------ Wilson head-to-head
d = pd.read_csv(f"{W}/headtohead_pairs.csv")
d["grp"] = pd.cut(d.days_apart, [-1, 30, 90, 1e9], labels=["<=30", "31-90", ">90"])
d["proj"] = d.A.astype(str).str.contains("2021") & d.B.astype(str).str.contains("2021")
rel = d.released_suprecal_pearson_r.notna()
for nm in ["norecal", "meanrecal"]:
    f = (d[f"released_{nm}_pearson_r"] / d.released_suprecal_pearson_r).clip(lower=0)
    for gname in ["<=30", "31-90", ">90"]:
        P("Table 3", f"{nm} (released-score pairs) {gname}", q(f[(d.grp == gname) & rel]))
for nm in ["whiten_only", "align_global", "align_continuity", "oracle_rotation"]:
    f = frac(d, f"{nm}_pearson_r")
    for gname in ["<=30", "31-90", ">90"]:
        P("Table 3", f"{nm} (all pairs) {gname}", q(f[d.grp == gname]))
    P("Table 3", f"{nm} 2021 project", q(f[d.proj]))
a30 = d.grp == "<=30"
P("Sec 5.1", "global search selects a reflection: all pairs / <=30 d", f"{d.est_is_reflection.mean():.3f} / {d.est_is_reflection[a30].mean():.3f}")
P("Sec 5.1", "within 0.3 (Frobenius) of oracle: all pairs / <=30 d", f"{(d.rot_err_global_vs_oracle<0.3).mean():.3f} / {(d.rot_err_global_vs_oracle[a30]<0.3).mean():.3f}")
P("Sec 5.1", "continuity beats mean recalibration, <=30 d", f"{(d.align_continuity_pearson_r[a30] > d.meanrecal_pearson_r[a30]).mean():.3f}")
P("Sec 5.1", "oracle - mean recal, median paired gain (Pearson), <=30 d", f"{(d.oracle_rotation_pearson_r - d.meanrecal_pearson_r)[a30].median():.4f}")
ang = d.oracle_angle_deg.abs()
P("Sec 5.1", "median oracle angle: <=30 d / >400 d", f"{ang[a30].median():.1f} / {ang[d.days_apart>400].median():.1f}")

# latent / temporal / orientation
L = pd.read_csv(f"{W}/headtohead_latent_pairs.csv"); l30 = L.days_apart <= 30
for k in (4, 6):
    diff = L[f"own{k}_oracle_pearson_r"] - L["HMM-Stabilizer_pearson_r"]
    P("S2.4", f"k={k} label-fitted orthogonal map minus HMM+stabilizer, <=30 d", f"median {diff[l30].median():+.3f}, better in {(diff[l30]>0).mean():.2f}")
    P("S2.4", f"k={k} continuity improves unmapped plane, <=30 d", f"{(L[f'shared{k}_continuity_pearson_r']>L[f'shared{k}_nomap_pearson_r'])[l30].mean():.3f}")
T = pd.read_csv(f"{W}/headtohead_temporal_pairs.csv"); t30 = T.days_apart <= 30; t90 = (T.days_apart > 30) & (T.days_apart <= 90)
for k in (4, 6):
    for nm in ("temporal", "combined"):
        P("S12", f"k={k} {nm}: plane within tolerance, <=30 d / 31-90 d", f"{T[f'own{k}_{nm}_recovered'][t30].mean():.3f} / {T[f'own{k}_{nm}_recovered'][t90].mean():.3f}")
        P("S12", f"k={k} {nm}: median smallest principal cosine, <=30 d / 31-90 d", f"{T[f'own{k}_{nm}_planecos_min'][t30].median():.3f} / {T[f'own{k}_{nm}_planecos_min'][t90].median():.3f}")
    P("S2.4", f"k={k} temporal cos > density cos, all pairs", f"{(T[f'own{k}_temporal_planecos_min']>T[f'own{k}_planecos_min']).mean():.3f}")
    dd = T[f"own{k}_temporal_planeorient_pearson_r"] - T.meanrecal_pearson_r
    P("S2.4", f"k={k} temporal plane + labelled orientation minus mean recal, <=30 d", f"median {dd[t30].median():.3f}, better in {(dd[t30]>0).mean():.2f}")
    P("S2.4", f"k={k} misfit, all pairs: temporal / label-fitted", f"{T[f'own{k}_temporal_misfit'].median():.4f} / {T[f'own{k}_ref_fingerprint_oracle_misfit'].median():.4f}")
O = pd.read_csv(f"{W}/headtohead_orient_pairs.csv")
for nm, mask in [("all (<=91 d)", O.days_apart >= 0), ("<=30 d", O.days_apart <= 30)]:
    x = O[mask]
    P("S2.4", f"orientation given plane, {nm}: n, within 22.5deg (k4,k6), reflection (k4,k6)",
      f"{len(x)}, {x.own4_orient_ok.mean():.3f},{x.own6_orient_ok.mean():.3f}, {x.own4_orient_reflection.mean():.3f},{x.own6_orient_reflection.mean():.3f}")

# whole-trial resampling
I = pd.read_csv(f"{W}/headtohead_trials_irreg5_pairs.csv"); U = pd.read_csv(f"{W}/headtohead_trials_unif8_pairs.csv")
i30 = I.days_apart <= 30
for k in (4, 6):
    for nm in ("temporal", "combined"):
        P("S15", f"k={k} {nm} irregular: beats mean recal, <=30 d (n={i30.sum()})", f"{(I[f'own{k}_{nm}_pearson_r']>I.meanrecal_pearson_r)[i30].mean():.3f}")
M = I.merge(U, on=["A", "B"], suffixes=("_i", "_u")); M = M[M.days_apart_i <= 30]
for k in (4, 6):
    fi = (M[f"own{k}_combined_pearson_r_i"] / M["suprecal_pearson_r_i"]).clip(lower=0)
    fu = (M[f"own{k}_combined_pearson_r_u"] / M["suprecal_pearson_r_u"]).clip(lower=0)
    P("S2.6", f"k={k} combined irregular vs symmetric, paired Wilcoxon p (2-sided), n={len(M)}", f"{wilcoxon(fi, fu).pvalue:.2e}")
P("S2.6", "best variant beats mean recal (<=30 d)", f"{max((I[f'own{k}_{nm}_pearson_r']>I.meanrecal_pearson_r)[i30].mean() for k in (4,6) for nm in ('temporal','combined')):.3f}")

# Sabes
S = pd.read_csv(f"{R}/sabes/sabes_pairs.csv")
Si = S[S.design == "irregular5"].set_index(["A", "B"]); Su = S[S.design == "uniform8"].set_index(["A", "B"]); ix = Si.index.intersection(Su.index)
for k in (4, 6):
    dec = f"own{k}_oracleplane_density_pearson_r"; an = f"own{k}_orient_abs_angle_deg"
    fi = (Si.loc[ix, dec] / Si.loc[ix, "suprecal_pearson_r"]).clip(lower=0); fu = (Su.loc[ix, dec] / Su.loc[ix, "suprecal_pearson_r"]).clip(lower=0)
    P("S2.8", f"k={k} orientation within 22.5deg irregular/symmetric (of {len(ix)}); median error; p(angle), p(decoding)",
      f"{int(Si.loc[ix,f'own{k}_orient_ok'].sum())}/{int(Su.loc[ix,f'own{k}_orient_ok'].sum())}; {Si.loc[ix,an].median():.0f}/{Su.loc[ix,an].median():.0f} deg; {wilcoxon(Si.loc[ix,an],Su.loc[ix,an]).pvalue:.3f}, {wilcoxon(fi,fu).pvalue:.3f}")

# NoMAD
N = pd.read_csv(f"{R}/real_nomad/real_nomad_reps.csv" if os.path.exists(f"{R}/real_nomad/real_nomad_reps.csv") else f"{R}/real_nomad/real_nomad_summary.csv")
if "rep" in N:
    for des, x in N.groupby("design", sort=False):
        P("S16", f"{des[:34]}: recovery, median angle err, mean R2 (unaligned, label-free)", f"{x.success.mean():.3f}, {x.angle_err_deg.median():.0f}, {x.r2_unaligned.mean():.2f}, {x.r2_labelfree_orth.mean():.2f}")

# ---- composite-context and robust-design extension (tables are generated by make_ext_assets.py) ----
for _n in ("e14_cap", "e14_recovery", "e14_reference", "e15_simulate", "e15_paired", "e15_population", "e16_composite_freq", "e16b_fewtarget_control", "e17_test"):
    print(f"\n[extension] {_n}"); print(pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", _n + ".csv")).drop(columns=["angles_deg"], errors="ignore").to_string(index=False))
