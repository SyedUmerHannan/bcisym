"""E9: cost of a design beyond target-selection entropy: target separability (minimum angular gap) and the Bayes error of identifying the intended target from the noisy direction.
Also compares irregular geometry with frequency skews at equal or lower cost. -> results/e9_costs.csv"""
import sys, os, csv
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from scipy.special import i0e
from bcisym import *

def bayes_err(angles, p, kappa=20.0, n=400_000, seed=0):
    rng = np.random.default_rng(seed); p = np.asarray(p, float) / np.sum(p); a = np.asarray(angles)
    i = rng.choice(len(a), size=n, p=p); th = a[i] + rng.vonmises(0, kappa, size=n)
    score = np.log(p)[None] + kappa * np.cos(th[:, None] - a[None])
    return float(np.mean(np.argmax(score, 1) != i))
def min_gap(angles):
    a = np.sort(np.asarray(angles) % (2 * np.pi)); g = np.diff(np.r_[a, a[0] + 2 * np.pi]); return float(np.degrees(g.min()))
opt = np.array([0.043, 0.098, 0.130, 0.248, 0.092, 0.096, 0.176, 0.117])
rows = []
reg = regular_angles(8)
cases = [("Regular, uniform", reg, np.ones(8)), ("Regular, skew eps=0.4", reg, skew_weights(8, 0.4)), ("Regular, skew eps=0.8", reg, skew_weights(8, 0.8)), ("Regular, optimized skew (0.15 bits)", reg, opt)]
for jit in (0.15, 0.25, 0.35, 0.5):
    cases.append((f"Irregular geometry, jitter {jit}", irregular_angles(8, 3, jitter=jit), np.ones(8)))
G = dihedral(8)
for name, ang, w in cases:
    d = Design2D(ang, w); a = design_audit(d, G, noise=0.1, n=60_000); p = np.asarray(w) / np.sum(w)
    rows.append([name, f"{-(p * np.log2(p)).sum():.4f}", f"{3 + (p * np.log2(p)).sum():.4f}", f"{min_gap(ang):.1f}", f"{100 * bayes_err(ang, p):.2f}", f"{a['H2_min']:.5f}", f"{a['n_sufficient']:.0f}"])
    print(rows[-1], flush=True)
with open("results/e9_costs.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["design", "entropy_bits", "loss_bits", "min_gap_deg", "bayes_target_error_pct", "H2_min", "n_sufficient"]); w.writerows(rows)
