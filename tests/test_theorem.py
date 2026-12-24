"""Numerical checks (run: python tests/test_theorem.py, ~1 min).
 1. Theorem A, group form: H^2(P, g#P) <= 2 A_G(P) for random designs and random dihedral groups.
 2. Ambiguity modes are right-multiplications Q -> Q g (Proposition 1): regular uniform 8-gon ties Q and Q g; irregular geometry does not.
 3. Theorem B bookkeeping: necessary <= sufficient, both infinite when H2min ~ 0.
 4. Estimator recovers a known rotation for an asymmetric design."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from scipy.ndimage import map_coordinates
from bcisym import *

rng = np.random.default_rng(0)
worst = 0.0
for t in range(30):
    m = int(rng.integers(2, 13)); k = int(rng.integers(2, 9))
    d = Design2D(rng.uniform(0, 2 * np.pi, m), rng.dirichlet(np.ones(m) * 2.0), kappa=float(rng.uniform(5, 60)), seed=t, n_norm=100_000)
    G = dihedral(k); A, H2 = d.sym_info(G, 60_000), d.max_h2_group(G, 10_000)
    if A > 0.01: worst = max(worst, H2 / (2 * A))
    assert H2 <= 2 * A * 1.05 + 2e-3, (m, k, A, H2)
print("1. Theorem A (group form) OK on 30 random designs; max H2/(2A) =", round(worst, 3))

def loglik(Zh, grid, Qc):
    idx = (Zh @ Qc + grid["L"]) / grid["dx"]
    return map_coordinates(grid["logp"], [idx[:, 0], idx[:, 1]], order=1, mode="nearest").sum()
Q = np.array([[np.cos(0.7), -np.sin(0.7)], [np.sin(0.7), np.cos(0.7)]]); g45 = dihedral(8)[2]       # rotation by 45 deg
for name, d, tie in [("regular uniform", Design2D(regular_angles(8)), True), ("irregular geometry", Design2D(irregular_angles(8, 5)), False)]:
    gr = make_grid_2d(d); Z = d.sample_z(800, np.random.default_rng(1)); Zh = Z @ Q.T
    gap = loglik(Zh, gr, Q) - loglik(Zh, gr, Q @ g45)
    assert (abs(gap) < 15) == tie, (name, gap)
    print(f"2. {name}: loglik(Q) - loglik(Q g) = {gap:.1f}")

a = design_audit(Design2D(regular_angles(8)), dihedral(8), noise=0.1, n=10_000)
assert a["n_necessary"] > 1e5 or np.isinf(a["n_necessary"]) or a["H2_min"] < 1e-3
b = design_audit(Design2D(irregular_angles(8, 3)), dihedral(8), noise=0.1, n=20_000)
assert b["n_necessary"] < b["n_sufficient"] < 1e4
print("3. Theorem B bookkeeping OK:", {k: round(v, 4) if isinstance(v, float) else v for k, v in b.items()})

d = Design2D(irregular_angles(8, 3)); gr = make_grid_2d(d); Zh = d.sample_z(500, np.random.default_rng(2)) @ Q.T + 0.1 * np.random.default_rng(3).normal(size=(500, 2))
assert rot_err(estimate_Q_2d(Zh, gr), Q) < 0.2
print("4. Estimator recovers a known rotation: OK\nALL TESTS PASSED")
