"""Tables and figures from results/*.csv -> results/*.png and printed summaries."""
import csv, collections
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

def rd(p): return list(csv.DictReader(open(p)))

# ---- E1 trade-off
e1 = rd("results/e1_tradeoff.csv")
byd = collections.OrderedDict()
for r in e1: byd.setdefault(r["design"], []).append(r)
print("E1: design | A_G (nats) | H2_G | target entropy (bits) | n95 | n95*A_G")
pts = []
for k, v in byd.items():
    A, H2, Hb = float(v[0]["A_G_nats"]), float(v[0]["H2_G"]), float(v[0]["target_entropy_bits"])
    n95 = next((int(r["n"]) for r in v if float(r["success"]) >= 0.95), None)
    print(f"{k:24s} {A:.4f} {H2:.4f} {Hb:.3f} {n95} {None if n95 is None else round(n95*A,2)}")
    if n95 and "skew" in k: pts.append((A, n95, k))
rnd = rd("results/e1_random_designs.csv")
ratio = np.array([float(r["ratio_H2_over_2A"]) for r in rnd]); A_ = np.array([float(r["A_G_nats"]) for r in rnd]); H_ = np.array([float(r["H2_G"]) for r in rnd])
mask = A_ > 0.01
print("E1 random designs: n=%d, max H2/(2A) = %.3f, median = %.3f, share violating bound (>1.05) = %.3f" % (len(ratio), ratio[mask].max(), np.median(ratio[mask]), (ratio[mask] > 1.05).mean()))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
pts.sort(); xa = np.array([p[0] for p in pts]); ya = np.array([p[1] for p in pts])
ax[0].loglog(xa, ya, "o-", label="measured n95 (frequency-skewed 8-gon)")
gx = np.logspace(np.log10(xa.min()) - .3, np.log10(xa.max()) + .3, 20)
ax[0].loglog(gx, 0.2 / gx, "k--", label="lower bound  n = 0.2 / A_G")
ax[0].set_xlabel("symmetry-breaking information A_G (nats)"); ax[0].set_ylabel("unlabeled samples for 95% correct alignment"); ax[0].legend(); ax[0].set_title("Uncertainty principle: n x A_G >= const")
ax[1].scatter(A_[mask], H_[mask], s=10, alpha=.6); gg = np.logspace(-2, 0, 10); ax[1].plot(gg, 2 * gg, "k--", label="H2 = 2 A_G (Theorem A)"); ax[1].plot(gg, gg, "g:", label="H2 = A_G")
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("A_G (nats)"); ax[1].set_ylabel("max Hellinger^2 to symmetry images"); ax[1].legend(); ax[1].set_title("Theorem A on 200 random designs")
plt.tight_layout(); plt.savefig("results/fig1_uncertainty.png", dpi=140)

# ---- E2 layouts
e2 = rd("results/e2_layouts.csv")
print("\nE2: success of label-free rotation recovery (n=200 / n=400)")
for lay in ["regular uniform", "irregular geometry", "regular + freq skew 0.3"]:
    for n in (200, 400):
        print(f"{lay:26s} n={n}: " + "  ".join(f"m={r['m']}:{float(r['success']):.2f}" for r in e2 if r["layout"] == lay and int(r["n"]) == n))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for lay, c in zip(["regular uniform", "irregular geometry", "regular + freq skew 0.3"], ["#d62728", "#2ca02c", "#1f77b4"]):
    s = [r for r in e2 if r["layout"] == lay and int(r["n"]) == 400]; ax[0].plot([int(r["m"]) for r in s], [float(r["success"]) for r in s], "o-", color=c, label=lay)
    s = [r for r in e2 if r["layout"] == lay and r["m"] == "8"]; ax[1].plot([int(r["n"]) for r in s], [float(r["success"]) for r in s], "o-", color=c, label=lay)
ax[0].set_xlabel("number of targets m (n = 400 samples)"); ax[0].set_ylabel("rotation recovered (fraction)"); ax[0].legend(); ax[0].set_title("Symmetric layouts are blind")
ax[1].set_xlabel("unlabeled samples n (m = 8)"); ax[1].set_ylabel("rotation recovered (fraction)"); ax[1].set_title("Sample requirement")
plt.tight_layout(); plt.savefig("results/fig2_layouts.png", dpi=140)

# ---- contamination
ct = rd("results/e2_contam.csv")
print("\nE2b: robustness to off-target intents (n=400; success)")
for lay in ["regular uniform", "irregular geometry", "regular + freq skew 0.3"]:
    for e0 in ("0.0", "0.3"):
        print(f"{lay:26s} model eps0={e0}: " + "  ".join(f"c={r['contam']}:{float(r['success']):.2f}" for r in ct if r["layout"] == lay and r["eps0_in_model"] == e0))

# ---- E3 / E4
e3 = rd("results/e3_sessions.csv"); e4 = rd("results/e4_3d.csv")
print("\nE3:"); [print(f"{r['method']:34s} labels/day={r['labels_per_day']:>4s} mean={r['mean_err']} median={r['median_err']} catastrophic={r['frac_catastrophic_gt_0.5']}") for r in e3]
print("\nE4 (3-D):"); [print(r) for r in e4]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
lf = [r for r in e3 if r["method"].startswith("label-free")] + [r for r in e3 if r["method"] == "second-order only"]
ax[0].bar(range(len(lf)), [float(r["frac_catastrophic_gt_0.5"]) for r in lf], color=["#d62728", "#2ca02c", "#1f77b4", "#7f7f7f"])
ax[0].set_xticks(range(len(lf))); ax[0].set_xticklabels([r["method"].replace("label-free, ", "").replace(" (8)", "") for r in lf], rotation=20, ha="right", fontsize=8)
ax[0].set_ylabel("fraction of days with catastrophic error (> 0.5)"); ax[0].set_title("Day-to-day rotation, zero labels (2-D)")
ax[1].bar(range(3), [float(r["success"]) for r in e4], color=["#d62728", "#1f77b4", "#2ca02c"]); ax[1].set_xticks(range(3)); ax[1].set_xticklabels([r["design"] for r in e4], rotation=15, ha="right", fontsize=8)
ax[1].set_ylabel("rotation recovered (fraction)"); ax[1].set_title("3-D intent (n = 400, random O(3))")
plt.tight_layout(); plt.savefig("results/fig3_sessions_3d.png", dpi=140)
