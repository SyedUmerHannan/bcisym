"""E17: two symmetric contexts (3+4) against controls with the SAME nominal target-selection entropy (1.79 bits).
Controls: 'alt-irregular' = alternating irregular 3- and 4-target layouts; 'single-skewed' = one irregular 4-target layout with skewed frequencies.
30 random layouts per family (min gap 45 deg, target error <= 1%), ranked on selection draws; best and median are then scored on fresh test draws.
usage: e17_entropy_matched.py select FAMILY | test   (both resumable; rerun until DONE)"""
import sys, os, json, time, csv
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from bcisym import *
from bcisym.composite import *
from bcisym.robust import target_error, min_gap_deg

H = (np.log2(3) + 2) / 2
SIG = (0.25, 0.5, 1.0)

def entropy(p): return float(-(p * np.log2(p)).sum())

def with_entropy(logits):
    lo, hi = 0.0, 50.0                                    # temperature chosen so that the entropy equals H
    for _ in range(60):
        b = (lo + hi) / 2; p = np.exp(b * logits); p /= p.sum()
        lo, hi = (b, hi) if entropy(p) > H else (lo, b)
    return p

def layout(family, k):
    """k-th feasible layout of a family: list of (angles, probs), one per context."""
    if family == "regular-3+4":
        return [(regular_angles(3), np.ones(3) / 3), (regular_angles(4, np.deg2rad(7.5)), np.ones(4) / 4)]
    rng = np.random.default_rng([17, {"alt-irregular": 1, "single-skewed": 2}[family], k])
    while True:
        ms = (3, 4) if family == "alt-irregular" else (4,)
        spec = []
        for m in ms:
            a = irregular_angles(m, int(rng.integers(1e9)), jitter=0.4) + rng.uniform(0, 2 * np.pi)
            spec.append((a, np.ones(m) / m if family == "alt-irregular" else with_entropy(rng.normal(size=m))))
        if all(min_gap_deg(a) >= 45 and target_error(Design2D(a, p, n_norm=20_000), 100_000) <= 0.01 for a, p in spec):
            return spec

def pooled(spec, probs):
    ds = [Design2D(a, p, n_norm=1000) for (a, _), p in zip(spec, probs)]
    U = np.vstack([d._sample_u(100_000, np.random.default_rng(3)) for d in ds])
    mu = U.mean(0); ev, V = np.linalg.eigh(np.cov(U.T)); Wh = V @ np.diag(ev ** -0.5) @ V.T
    for d in ds:
        d.mu, d.Wh, d.Whinv, d.logdet_Wh = mu, Wh, np.linalg.inv(Wh), float(np.log(np.linalg.det(Wh)))
    return ds

def recover(spec, sigma, seed, draws, trials):
    nom = pooled(spec, [p for _, p in spec]); grids = [make_grid_2d(d) for d in nom]
    per = []
    for k in range(draws):
        xi = np.random.default_rng([seed, int(sigma * 100), k]).normal(size=7)     # shared by all layouts
        rng = np.random.default_rng([seed + 1, int(sigma * 100), k])
        probs, j = [], 0
        for _, p in spec:
            q = p * np.exp(sigma * xi[j:j + len(p)]); probs.append(q / q.sum()); j += len(p)
        td = pooled(spec, probs) if sigma > 0 else nom
        ok = 0
        for _ in range(trials):
            Q = orth(rng.uniform(0, 360), rng.choice([1, -1])); c = rng.multinomial(400, np.ones(len(td)) / len(td))
            Zs = [d.sample_z(n, rng) @ Q.T + 0.1 * rng.normal(size=(n, 2)) for d, n in zip(td, c)]
            ok += rot_err(estimate_Q_joint(Zs, grids), Q) < 0.3
        per.append(ok / trials)
    return np.array(per)

def select(family):
    path = f"results/e17_select_{family}.json"
    st = json.load(open(path)) if os.path.exists(path) else {}
    t0 = time.time()
    for k in range(30):
        if str(k) in st: continue
        if time.time() - t0 > 250: break
        spec = layout(family, k); clean = recover(spec, 0.0, 1700, 1, 100).mean()
        st[str(k)] = [float(clean)] + [float(recover(spec, s, 1700, 10, 20).mean()) for s in SIG]
        json.dump(st, open(path, "w"))
    print(family, len(st), "of 30", "DONE" if len(st) == 30 else "RERUN")

def test():
    rows = [("regular-3+4", 0, "regular 3+4")]
    for fam in ("alt-irregular", "single-skewed"):
        st = json.load(open(f"results/e17_select_{fam}.json"))
        score = {int(k): np.mean(v) for k, v in st.items()}
        order = sorted(score, key=score.get)
        rows += [(fam, order[-1], f"{fam}, best of 30"), (fam, order[len(order) // 2], f"{fam}, median")]
    out = "results/e17_test.csv"; res = {}; cache = "results/e17_test_cache.json"; t0 = time.time()
    done = json.load(open(cache)) if os.path.exists(cache) else {}
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["design", "sigma", "mean", "ci_lo", "ci_hi", "minus_regular", "diff_lo", "diff_hi", "entropy_bits", "target_error"])
        for fam, k, name in rows:
            spec = layout(fam, k)
            H0 = np.mean([entropy(p) for _, p in spec]); err = np.mean([target_error(Design2D(a, p, n_norm=20_000)) for a, p in spec])
            for s in (0.0,) + SIG:
                key = f"{name}|{s}"
                if key not in done:
                    if time.time() - t0 > 220: print("RERUN"); return
                    done[key] = list(recover(spec, s, 2900, 40 if s > 0 else 1, 20 if s > 0 else 200)); json.dump(done, open(cache, "w"))
                per = np.array(done[key]); res[name, s] = per
                b = np.random.default_rng(9).choice(len(per), (4000, len(per))); lo, hi = np.percentile(per[b].mean(1), [2.5, 97.5])
                diff = per - res["regular 3+4", s]; dl, dh = np.percentile(diff[b].mean(1), [2.5, 97.5])
                w.writerow([name, s, f"{per.mean():.3f}", f"{lo:.3f}", f"{hi:.3f}", f"{diff.mean():.3f}", f"{dl:.3f}", f"{dh:.3f}", f"{H0:.3f}", f"{err:.4f}"]); f.flush()
    print("DONE")

if sys.argv[1] == "select": select(sys.argv[2])
else: test()
