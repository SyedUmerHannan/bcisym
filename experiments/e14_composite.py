"""E14: composite symmetry breaking (two symmetric layouts, known context).
usage: e14_composite.py cap | recovery 0 | recovery 1 | merge | alloc   -> results/e14_{cap,recovery,alloc}.csv"""
import sys, os, csv
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from bcisym import *
from bcisym.composite import *

NG, NOISE = 241, 0.1
_D, _H = {}, {}
def ctx(m, off):
    k = (m, round(off, 4))
    if k not in _D:
        d = Design2D(regular_angles(m, np.deg2rad(off)), seed=0); _D[k] = (d, make_grid_2d(d, noise=NOISE, ng=NG))
    return _D[k]
def h2(m, off):
    k = (m, round(off, 4))
    if k not in _H:
        _H[k] = images_h2_all(ctx(m, off)[1])
    return _H[k]
def best_beta(m, n): return 90.0 / np.lcm(m, n)          # offset that keeps reflection axes furthest apart
PAIRS = [(3, 4), (3, 5), (4, 5), (5, 8), (7, 8), (4, 8)]  # (4,8) shares C4: negative control

def cap():
    with open("results/e14_cap.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["m1", "m2", "beta_deg", "rot_margin", "refl_margin", "cap", "cap_delta_deg"])
        for m, n in PAIRS:
            phi, det, a = h2(m, 0.0); delta = 180.0 / np.lcm(m, n)
            # cap of the proposition: rho H2(P_c, R_delta P_c), minimised over the two contexts (rho = 1/2)
            caps = []
            for mm, off in ((m, 0.0), (n, 0.0)):
                p2, d2, v = h2(mm, off); sel = (d2 == 1) & ((np.abs((p2 + 180) % 360 - 180)) <= delta + 1e-9)
                caps.append(0.5 * v[sel].max())
            for frac in (0.0, 0.5, 1.0):
                beta = frac * best_beta(m, n)
                b = h2(n, beta)[2]
                rm, fm = margins([a, b], (0.5, 0.5), phi, det)
                w.writerow([m, n, f"{beta:.4f}", f"{rm:.6f}", f"{fm:.6f}", f"{min(caps):.6f}", f"{delta:.3f}"]); f.flush()
                print(m, n, round(beta, 3), f"rot {rm:.5f} refl {fm:.6f} cap {min(caps):.6f}", flush=True)

def recovery(part, trials=200):
    conds = [("regular 8 alone", [(8, 0.0)], True), ("regular 5 alone", [(5, 0.0)], True),
             ("regular 3 alone", [(3, 0.0)], True), ("regular 4 alone", [(4, 0.0)], True)]
    for m, n in [(3, 4), (4, 5), (5, 8), (4, 8)]:
        conds.append((f"{m}+{n} joint", [(m, 0.0), (n, best_beta(m, n))], True))
    conds.append(("3+4 context unknown", [(3, 0.0), (4, best_beta(3, 4))], False))
    irr = Design2D(irregular_angles(8, 5)); irr_g = make_grid_2d(irr, ng=NG)
    conds.append(("irregular 8 (single layout)", None, True))
    with open(f"results/e14_recovery_part{part}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["condition", "n", "trials", "recovered", "handedness_correct"])
        for ci, (name, spec, known) in enumerate(conds):
            if ci % 2 != part:
                continue
            ds = [irr] if spec is None else [ctx(*s)[0] for s in spec]
            gs = [irr_g] if spec is None else [ctx(*s)[1] for s in spec]
            rho = [1 / len(ds)] * len(ds)
            for n in (100, 200, 400, 800, 1600):
                ok = hand = 0; rng = np.random.default_rng([14, ci, n])
                for _ in range(trials):
                    Q = orth(rng.uniform(0, 360), rng.choice([1, -1]))
                    counts = rng.multinomial(n, rho)
                    Zs = [d.sample_z(c, rng) @ Q.T + NOISE * rng.normal(size=(c, 2)) for d, c in zip(ds, counts)]
                    if known: Qh = estimate_Q_joint(Zs, gs)
                    else: Qh = estimate_Q_joint([np.vstack(Zs)], [pooled_grid(gs, rho)])
                    ok += rot_err(Qh, Q) < 0.3; hand += np.sign(np.linalg.det(Qh)) == np.sign(np.linalg.det(Q))
                w.writerow([name, n, trials, f"{ok / trials:.3f}", f"{hand / trials:.3f}"]); f.flush()
                print(name, n, ok / trials, hand / trials, flush=True)

def alloc():
    with open("results/e14_alloc.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["m1", "m2", "rho1", "rot_margin", "refl_margin"])
        for m, n in [(3, 4), (4, 5), (5, 8)]:
            phi, det, a = h2(m, 0.0); b = h2(n, best_beta(m, n))[2]
            for r in np.arange(0, 1.0001, 0.05):
                rm, fm = margins([a, b], (r, 1 - r), phi, det)
                w.writerow([m, n, f"{r:.2f}", f"{rm:.6f}", f"{fm:.6f}"])
            print(m, n, "done", flush=True)

def merge():
    import pandas as pd
    d = pd.concat([pd.read_csv(f"results/e14_recovery_part{i}.csv") for i in (0, 1)])
    d.to_csv("results/e14_recovery.csv", index=False); print(d.pivot(index="condition", columns="n", values="recovered"))
    print(d.pivot(index="condition", columns="n", values="handedness_correct"))

if sys.argv[1] == "recovery": recovery(int(sys.argv[2]))
else: {"cap": cap, "merge": merge, "alloc": alloc}[sys.argv[1]]()
