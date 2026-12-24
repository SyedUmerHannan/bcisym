"""E1: symmetry-breaking uncertainty principle. (a) skewed regular 8-gon: n95 vs symmetry-breaking information A_G;
(b) random designs x random dihedral groups: tightness of H^2_G <= 2 A_G.  -> results/e1_tradeoff.csv, e1_random_designs.csv"""
import sys, os, csv
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from bcisym import *

rng = np.random.default_rng(11)
NS = [25, 50, 100, 200, 400, 800, 1600, 3200, 6400]
TR = 50
G8 = dihedral(8)

def succ_rate(d, g, n, rng, noise=0.1):
    ok = 0
    for _ in range(TR):
        ph = rng.uniform(0, 2 * np.pi); s = rng.choice([1, -1])
        Q = np.array([[np.cos(ph), -np.sin(ph) * s], [np.sin(ph), np.cos(ph) * s]])
        Z = d.sample_z(n, rng); Zh = Z @ Q.T + noise * rng.normal(size=Z.shape)
        ok += rot_err(estimate_Q_2d(Zh, g, step_deg=3), Q) < 0.3
    return ok / TR

designs = [("regular uniform", Design2D(regular_angles(8)))] + \
          [(f"regular skew eps={e}", Design2D(regular_angles(8), skew_weights(8, e))) for e in (0.03, 0.06, 0.1, 0.2, 0.4, 0.8)] + \
          [("irregular uniform", Design2D(irregular_angles(8, 3)))]
with open("results/e1_tradeoff.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["design", "A_G_nats", "H2_G", "target_entropy_bits", "n", "success"])
    for name, d in designs:
        g = make_grid_2d(d); A = d.sym_info(G8); H2 = d.max_h2_group(G8); Hb = d.target_entropy_bits()
        for n in NS:
            s = succ_rate(d, g, n, rng)
            w.writerow([name, f"{A:.6f}", f"{H2:.6f}", f"{Hb:.4f}", n, s]); f.flush()
            if s >= 0.99: break
        print(name, "A_G", round(A, 5), "H2_G", round(H2, 5), flush=True)

with open("results/e1_random_designs.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["m_targets", "k_group", "kappa", "A_G_nats", "H2_G", "ratio_H2_over_2A"])
    for t in range(200):
        m = int(rng.integers(2, 13)); k = int(rng.integers(2, 13))
        d = Design2D(rng.uniform(0, 2 * np.pi, m), rng.dirichlet(np.ones(m) * rng.choice([0.5, 1, 3, 10, 50])), kappa=float(rng.uniform(3, 80)), seed=100 + t)
        G = dihedral(k); A, H2 = d.sym_info(G, 60_000), d.max_h2_group(G, 12_000)
        w.writerow([m, k, f"{d.kappa:.1f}", f"{A:.6f}", f"{H2:.6f}", f"{H2 / (2 * A):.4f}"])
print("E1 done")
