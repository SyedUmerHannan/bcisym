"""E13: numerical check of the leading-order price law  H2_min <= m/(2(m-1)) * A_G  for a cyclic group of order m, in the discrete eight-target model (no noise, no whitening).
Maximises H2_min over visit frequencies at fixed loss D(p||u), for rotations only (C_8) and for rotations plus reflections (D_8). -> results/e13_pricelaw.csv"""
import sys, os, csv
import numpy as np
from scipy.optimize import minimize
m = 8; idx = np.arange(m)
def shifts(kind):
    S = [np.roll(idx, k) for k in range(1, m)]
    if kind == "D8": S += [np.roll(idx[::-1], k) for k in range(m)]
    return S
def h2(p, q): return 1 - np.sum(np.sqrt(p * q))
def kl(p): return float(np.sum(p * np.log(p * m)))
rng = np.random.default_rng(0); rows = []
for kind in ("C8", "D8"):
    S = shifts(kind)
    for target in (1e-4, 1e-3, 1e-2, 5e-2):
        best = (-1, None)
        for rs in range(40):
            x0 = rng.normal(size=m) * np.sqrt(2 * target)
            def p_of(x): p = np.exp(x - x.max()); return p / p.sum()
            cons = [{"type": "eq", "fun": lambda x: kl(p_of(x)) - target}]
            obj = lambda z: -min(h2(p_of(z[:m]), p_of(z[:m])[s]) for s in S) + 0.0 * z[m]
            z0 = np.r_[x0, 0.0]
            r = minimize(lambda z: obj(z), z0, constraints=[{"type": "eq", "fun": lambda z: kl(p_of(z[:m])) - target}], method="SLSQP", options=dict(maxiter=300, ftol=1e-14))
            if r.success or True:
                p = p_of(r.x[:m]); val = min(h2(p, p[s]) for s in S); k_ = kl(p)
                if abs(k_ - target) < 0.02 * target and val > best[0]: best = (val, p)
        ratio = best[0] / target if best[1] is not None else float("nan")
        rows.append([kind, target, f"{best[0]:.6g}", f"{ratio:.4f}", f"{m / (2 * (m - 1)):.4f}"]); print(rows[-1], flush=True)
with open("results/e13_pricelaw.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["group", "loss_nats", "H2_min_best", "ratio_H2min_over_loss", "bound_m_over_2(m-1)"]); w.writerows(rows)
