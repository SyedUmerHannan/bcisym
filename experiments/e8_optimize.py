"""E8: optimal visit-frequency skew on a regular 8-gon: maximise H2_min (hardest symmetric image) at a fixed entropy loss. -> results/e8_optimize.csv"""
import sys, os, csv, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from scipy.optimize import minimize
from bcisym import *
G = dihedral(8); ang = regular_angles(8)
def mk(p): return Design2D(ang, p, n_norm=60_000, seed=0)
def h2min(p): return min(mk(p).h2_group_list(G, n=12_000, seed=3))
def loss_bits(p): p = p / p.sum(); return float(3.0 - (-(p * np.log2(p)).sum()))
def softmax(l): e = np.exp(l - l.max()); return e / e.sum()
def eps_for_loss(target):
    lo, hi = 0.0, 0.99
    for _ in range(40):
        mid = (lo + hi) / 2
        if loss_bits(skew_weights(8, mid)) < target: lo = mid
        else: hi = mid
    return (lo + hi) / 2
rows = []
for budget in (0.005, 0.02, 0.05, 0.15):
    t0 = time.time(); e = eps_for_loss(budget); p0 = skew_weights(8, e); base = h2min(p0)
    obj = lambda l: -h2min(softmax(l)) + 20.0 * max(0.0, loss_bits(softmax(l)) - budget) ** 2 * 100
    r = minimize(obj, np.log(p0), method="Nelder-Mead", options=dict(maxiter=260, xatol=1e-3, fatol=1e-6))
    popt = softmax(r.x); opt = h2min(popt)
    rows.append([budget, f"{loss_bits(p0):.4f}", f"{base:.5f}", f"{loss_bits(popt):.4f}", f"{opt:.5f}", " ".join(f"{x:.3f}" for x in popt)])
    print(rows[-1], round(time.time() - t0), "s", flush=True)
with open("results/e8_optimize.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["entropy_loss_budget_bits", "golden_skew_loss_bits", "golden_skew_H2min", "optimized_loss_bits", "optimized_H2min", "optimized_weights"]); w.writerows(rows)
