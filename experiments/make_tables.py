"""Regenerates every table in the paper from results/*.csv -> results/tables.md (so paper numbers can be diffed against raw outputs)."""
import csv, collections
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
rd = lambda p: list(csv.DictReader(open(p)))
out = []
def table(title, head, rows): out.append(f"\n**{title}**\n\n| " + " | ".join(head) + " |\n| " + " | ".join(["---"] * len(head)) + " |\n" + "\n".join("| " + " | ".join(str(c) for c in r) + " |" for r in rows))
# E1 + E6
e1 = rd("results/e1_tradeoff.csv"); e6 = {r["design"]: r for r in rd("results/e6_theoremB.csv")}
by = collections.OrderedDict(); [by.setdefault(r["design"], []).append(r) for r in e1]
rows = []
for k, v in by.items():
    A, H2, Hb = float(v[0]["A_G_nats"]), float(v[0]["H2_G"]), float(v[0]["target_entropy_bits"]); n95 = next((int(r["n"]) for r in v if float(r["success"]) >= 0.95), None)
    r6 = e6[k]; hmin = float(r6["H2_min"])
    rows.append([k, f"{A:.4f}", f"{H2:.4f}", f"{hmin:.4f}" if hmin > 1e-4 else "~0 (below MC noise)", f"{3-Hb:.3f}", r6["n_necessary"] if r6["n_necessary"] != "inf" else "inf", r6["n_sufficient"] if r6["n_sufficient"] != "inf" else "inf", n95 if n95 else "not reached"])
table("E1/E6", ["Design", "A_G (nats)", "max H2 (noise-free)", "H2_min (noisy law)", "entropy loss (bits)", "n necessary", "n sufficient", "n95 measured"], rows)
e2 = rd("results/e2_layouts.csv")
rows = [[lay] + [next(r["success"] for r in e2 if r["layout"] == lay and r["m"] == str(m) and r["n"] == "400") for m in (3, 4, 6, 8, 12)] for lay in ["regular uniform", "irregular geometry", "regular + freq skew 0.3"]]
table("E2 (n=400)", ["layout", "m=3", "m=4", "m=6", "m=8", "m=12"], rows)
table("E3", ["method", "labels/day", "mean", "median", "catastrophic"], [[r["method"], r["labels_per_day"], r["mean_err"], r["median_err"], r["frac_catastrophic_gt_0.5"]] for r in rd("results/e3_sessions.csv")])
table("E4 (3-D)", ["design", "n", "success", "mean err", "median err"], [[r["design"], r["n"], r["success"], r["mean_err"], r["median_err"]] for r in rd("results/e4_3d.csv")])
e5 = rd("results/e5_mismatch.csv")
for test in collections.OrderedDict.fromkeys(r["test"] for r in e5):
    sub = [r for r in e5 if r["test"] == test]; lv = list(collections.OrderedDict.fromkeys(r["level"] for r in sub))
    table("E5: " + test, ["design"] + lv, [[dn] + [f"{float(next(r['success'] for r in sub if r['design'] == dn and r['level'] == l)):.2f}" for l in lv] for dn in collections.OrderedDict.fromkeys(r["design"] for r in sub)])
table("E5c diagnosis", ["sigma_f", "case", "success"], [[r["sigma_f"], r["case"], r["success"]] for r in rd("results/e5c_diagnose.csv")])
table("E5d affine refinement", ["sigma_f", "estimator", "success", "median RMSE"], [[r["freq_change_sigma"], r["estimator"], r["success"], r["median_rmse"]] for r in rd("results/e5d_affine.csv")])
table("E7 letters", ["arrangement", "A_G", "H2_min", "n nec.", "n suff.", "entropy (bits)", "n", "success"], [[r[k] for k in ("arrangement", "A_G_nats", "H2_min", "n_necessary", "n_sufficient", "entropy_bits", "n", "success")] for r in rd("results/e7_letters.csv")])
table("E8b optimized skew", ["budget (bits)", "design", "loss (bits)", "H2_min (fresh, noisy)", "n sufficient", "recovery at n=400"], [[r["budget_bits"], r["design"], r["loss_bits"], r["H2min_fresh_noisy"], r["n_sufficient"], f"{float(r['recovery_at_n']):.2f}"] for r in rd("results/e8b_validate.csv")])
open("results/tables.md", "w").write("\n".join(out)); print("\n".join(out))
# figure 4: Theorem B band + optimized skew
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
pts = [(float(r["H2_min"]), float(r["n_necessary"]), float(r["n_sufficient"]), float(r["n95_measured"])) for r in rd("results/e6_theoremB.csv") if r["n95_measured"] and r["n_necessary"] != "inf"]
pts.sort(); h = np.array([p[0] for p in pts])
ax[0].loglog(h, [p[1] for p in pts], "g--", label="necessary (Le Cam, hardest pair)"); ax[0].loglog(h, [p[2] for p in pts], "r--", label="sufficient (ML + union bound)")
ax[0].loglog(h, [p[3] for p in pts], "ko-", label="measured n95"); ax[0].set_xlabel("H2_min (hardest symmetric image, noisy law)"); ax[0].set_ylabel("unlabeled samples"); ax[0].legend(); ax[0].set_title("Theorem B: two-sided sample complexity")
v = rd("results/e8b_validate.csv"); b = sorted({float(r["budget_bits"]) for r in v})
for nm, c in [("golden-ratio skew", "#1f77b4"), ("optimized skew", "#d62728")]:
    ax[1].plot(b, [float(next(r["n_sufficient"] for r in v if float(r["budget_bits"]) == x and r["design"] == nm)) for x in b], "o-", color=c, label=nm)
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("entropy loss budget (bits per selection)"); ax[1].set_ylabel("sufficient n (95%)"); ax[1].legend(); ax[1].set_title("Optimized visit-frequency skew")
plt.tight_layout(); plt.savefig("results/fig4_theoremB_optimize.png", dpi=140)
