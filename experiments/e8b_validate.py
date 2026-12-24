"""E8b: independent validation of the optimized skews with the noisy-law audit (fresh Monte-Carlo seeds) and simulated recovery at fixed n. -> results/e8b_validate.csv"""
import sys, os, csv
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from bcisym import *
rng = np.random.default_rng(111); G = dihedral(8); ang = regular_angles(8)
rows = list(csv.DictReader(open("results/e8_optimize.csv")))
def loss_bits(p): p = np.asarray(p) / np.sum(p); return float(3.0 + (p * np.log2(p)).sum())
def eps_for(target):
    lo, hi = 0.0, 0.99
    for _ in range(40):
        mid = (lo + hi) / 2
        if loss_bits(skew_weights(8, mid)) < target: lo = mid
        else: hi = mid
    return (lo + hi) / 2
def recover(d, n, TR=60):
    g = make_grid_2d(d); ok = 0
    for _ in range(TR):
        ph = rng.uniform(0, 2 * np.pi); s = rng.choice([1, -1]); Q = np.array([[np.cos(ph), -np.sin(ph) * s], [np.sin(ph), np.cos(ph) * s]])
        Z = d.sample_z(n, rng); ok += rot_err(estimate_Q_2d(Z @ Q.T + 0.1 * rng.normal(size=Z.shape), g), Q) < 0.3
    return ok / TR
with open("results/e8b_validate.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["budget_bits", "design", "loss_bits", "H2min_fresh_noisy", "n_sufficient", "recovery_at_n"])
    for r in rows:
        b = float(r["entropy_loss_budget_bits"]); popt = np.array([float(x) for x in r["optimized_weights"].split()]); pg = skew_weights(8, eps_for(float(r["golden_skew_loss_bits"])))
        n_eval = 400
        for name, p in [("golden-ratio skew", pg), ("optimized skew", popt)]:
            d = Design2D(ang, p); a = design_audit(d, G, noise=0.1, n=60_000)
            w.writerow([b, name, f"{loss_bits(p):.4f}", f"{a['H2_min']:.5f}", f"{a['n_sufficient']:.0f}", recover(d, n_eval)]); f.flush()
            print(b, name, round(loss_bits(p), 4), round(a["H2_min"], 5), round(a["n_sufficient"]), flush=True)
