"""E10: finer test of Theorem 2 with deterministic (quadrature) H2_min. Predictions for a fine sweep of frequency skews and irregular geometries; measured n95 where reachable
(geometric sample-size grid, log-linear interpolation of the 95% crossing). -> results/e10_sweep.csv"""
import sys, os, csv
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from bcisym import *
rng = np.random.default_rng(1010); TR = 40; G8 = dihedral(8)
NGRID = [int(round(25 * 1.5 ** k)) for k in range(0, 16)]                        # 25 ... ~16,000
def success(d, g, n, noise=0.1):
    ok = 0
    for _ in range(TR):
        ph = rng.uniform(0, 2 * np.pi); s = rng.choice([1, -1]); Q = np.array([[np.cos(ph), -np.sin(ph) * s], [np.sin(ph), np.cos(ph) * s]])
        Z = d.sample_z(n, rng); ok += rot_err(estimate_Q_2d(Z @ Q.T + noise * rng.normal(size=Z.shape), g, step_deg=3), Q) < 0.3
    return ok / TR
def n95(d, g, nmax=16000):
    prev = None
    for n in NGRID:
        if n > nmax: break
        s = success(d, g, n)
        if s >= 0.95:
            if prev is None or prev[1] >= 0.95: return n
            (n0, s0) = prev; t = (0.95 - s0) / (s - s0) if s > s0 else 1.0
            return float(np.exp(np.log(n0) + t * (np.log(n) - np.log(n0))))
        prev = (n, s)
    return None
designs = [("skew", e, Design2D(regular_angles(8), skew_weights(8, e))) for e in (0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8)] + \
          [("irregular", j, Design2D(irregular_angles(8, 3, jitter=j))) for j in (0.1, 0.15, 0.25, 0.35, 0.5)]
with open("results/e10_sweep.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["kind", "parameter", "A_G_nats", "loss_bits", "H2_min", "n_necessary", "n_sufficient", "n95_measured"])
    for kind, par, d in designs:
        a = design_audit(d, G8, noise=0.1); g = make_grid_2d(d)
        meas = n95(d, g) if (a["H2_min"] > 4e-4 and np.isfinite(a["n_sufficient"]) and a["n_sufficient"] < 1.2e5) else None
        w.writerow([kind, par, f"{a['A_G_nats']:.5f}", f"{3 - a['entropy_bits']:.4f}", f"{a['H2_min']:.6f}", f"{a['n_necessary']:.1f}", f"{a['n_sufficient']:.1f}", "" if meas is None else f"{meas:.1f}"]); f.flush()
        print(kind, par, f"H2min={a['H2_min']:.5f}", "nsuf", round(a["n_sufficient"]), "n95", meas, flush=True)
