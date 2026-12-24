"""E15: task geometry that stays recoverable when the user's visit frequencies change.
usage: e15_robust.py search nominal|h2worst|mismatch   (resumable; rerun until it prints DONE)
       e15_robust.py population | simulate"""
import sys, os, csv, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from bcisym import *
from bcisym.robust import *

REF = irregular_angles(8, 5)
MIN_GAP, MAX_ERR = min_gap_deg(REF), target_error(Design2D(REF, n_norm=100_000))   # confusion budget = the paper's irregular layout
def draws(seed, per_sigma):
    r = np.random.default_rng(seed)
    return [(r.normal(size=8), s) for s in (0.25, 0.5, 1.0) for _ in range(per_sigma)]
TRAIN = draws(1501, 10)
N_RANDOM, N_LOCAL, BUDGET_S = 120, 240, 270

def design(a): return Design2D(a, n_norm=100_000, seed=0)
def feasible(a): return min_gap_deg(a) >= MIN_GAP - 1e-9 and target_error(design(a), 100_000) <= MAX_ERR + 0.001
def score(a, obj):
    d = design(a)
    if obj == "nominal": return float(h2_margins(d, [(np.zeros(8), 0.0)])[0])
    if obj == "h2worst": return float(h2_margins(d, TRAIN[::3]).min())
    return float(np.mean(1 / (1 + np.exp(-np.clip(mismatch_margins(d, TRAIN) / 0.01, -50, 50)))))

def search(obj):
    path = f"results/e15_search_{obj}.json"
    st = json.load(open(path)) if os.path.exists(path) else dict(it=0, best=None, angles=None)
    t0 = time.time()
    while st["it"] < N_RANDOM + N_LOCAL and time.time() - t0 < BUDGET_S:
        rng = np.random.default_rng([15, {"nominal": 0, "h2worst": 1, "mismatch": 2}[obj], st["it"]])
        for _ in range(200):
            if st["it"] < N_RANDOM: a = irregular_angles(8, int(rng.integers(1e9)), jitter=0.4)
            else:
                a = np.array(st["angles"]); k = rng.choice(8, size=int(rng.integers(1, 3)), replace=False)
                a[k] += np.deg2rad(rng.normal(0, 6, len(k)))
            if feasible(a): break
        else:
            st["it"] += 1; continue
        v = score(a, obj)
        if st["best"] is None or v > st["best"]: st.update(best=v, angles=[float(x) for x in a])
        st["it"] += 1; json.dump(st, open(path, "w"))
    print(obj, st["it"], "of", N_RANDOM + N_LOCAL, "best", round(st["best"], 5), "DONE" if st["it"] >= N_RANDOM + N_LOCAL else "RERUN")

def designs():
    D = {"regular": regular_angles(8), "irregular (paper)": REF}
    for name, obj in (("optimized: nominal H2min", "nominal"), ("optimized: worst-case H2min", "h2worst"), ("optimized: mismatch margin", "mismatch")):
        D[name] = np.array(json.load(open(f"results/e15_search_{obj}.json"))["angles"])
    return D

def population():
    """Large-sample recovery fraction on 100 held-out draws per sigma; also 30 random feasible layouts."""
    test = draws(2602, 100)
    D = designs(); rng = np.random.default_rng(77); k = 0
    while k < 30:
        a = irregular_angles(8, int(rng.integers(1e9)), jitter=0.4)
        if feasible(a): D[f"random {k}"] = a; k += 1
    with open("results/e15_population.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["design", "sigma", "frac_recoverable", "H2min_nominal", "target_error", "min_gap_deg", "angles_deg"])
        for name, a in D.items():
            d = design(a); M = mismatch_margins(d, test) > 0; h = h2_margins(d, [(np.zeros(8), 0.0)])[0]
            for j, s in enumerate((0.25, 0.5, 1.0)):
                w.writerow([name, s, f"{M[100*j:100*(j+1)].mean():.2f}", f"{h:.5f}", f"{target_error(d):.4f}", f"{min_gap_deg(a):.2f}",
                            " ".join(f"{x:.1f}" for x in np.sort(np.degrees(a) % 360))]); f.flush()
            print(name, M.reshape(3, 100).mean(1), flush=True)

def simulate():
    """Finite-sample check with the protocol of e5e (n=400, 20 draws x 20 trials); draws and seeds are shared across designs."""
    D = designs(); res = {}
    with open("results/e15_simulate.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["design", "sigma", "mean", "ci_lo", "ci_hi", "draws"])
        for name, a in D.items():
            d = design(a); g = make_grid_2d(d)
            for si, sg in enumerate((0.0, 0.25, 0.5, 1.0)):
                nd, tr = (20, 20) if sg > 0 else (1, 100); per = []
                for k in range(nd):
                    xi = np.random.default_rng([555, si, k]).normal(size=8); rng = np.random.default_rng([556, si, k])
                    td = d if sg == 0 else perturbed(d, xi, sg); ok = 0
                    for _ in range(tr):
                        ph = rng.uniform(0, 2 * np.pi); s = rng.choice([1, -1]); Q = np.array([[np.cos(ph), -np.sin(ph) * s], [np.sin(ph), np.cos(ph) * s]])
                        Z = td.sample_z(400, rng); ok += rot_err(estimate_Q_2d(Z @ Q.T + 0.1 * rng.normal(size=Z.shape), g), Q) < 0.3
                    per.append(ok / tr)
                per = np.array(per); res[name, sg] = per
                b = np.random.default_rng(9).choice(len(per), (2000, len(per))); lo, hi = np.percentile(per[b].mean(1), [2.5, 97.5])
                w.writerow([name, sg, f"{per.mean():.3f}", f"{lo:.3f}", f"{hi:.3f}", len(per)]); f.flush(); print(name, sg, round(per.mean(), 3), flush=True)
    with open("results/e15_paired.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["design", "sigma", "minus_irregular_paper", "ci_lo", "ci_hi"])
        for (name, sg), per in res.items():
            if sg == 0 or name == "irregular (paper)": continue
            diff = per - res["irregular (paper)", sg]; b = np.random.default_rng(10).choice(20, (4000, 20))
            lo, hi = np.percentile(diff[b].mean(1), [2.5, 97.5]); w.writerow([name, sg, f"{diff.mean():.3f}", f"{lo:.3f}", f"{hi:.3f}"])

if sys.argv[1] == "search": search(sys.argv[2])
else: {"population": population, "simulate": simulate}[sys.argv[1]]()
