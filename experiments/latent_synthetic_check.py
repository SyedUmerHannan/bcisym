"""Synthetic check of the intent-plane search (experiments/wilson_latent_alignment.py): plane and orientation recovery for a skewed design with strong signal, a uniform radial-8 design, and a skewed design with weak signal.
Expected: the plane is found in all three (principal cosine near 1); the orientation inside it is recovered only for the skewed designs (planedist near 0), and is random for the uniform design.
Usage: python experiments/latent_synthetic_check.py"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
import numpy as np, wilson_latent_alignment as w
d, kt, nn = 24, 6, 8000
cases = (("skewed, strong", [.3, .05, .2, .05, .1, .1, .1, .1], 2.0), ("uniform radial-8, strong", [1] * 8, 2.0), ("skewed, weak", [.3, .05, .2, .05, .1, .1, .1, .1], 0.8))
for name, p, gain in cases:
    p = np.array(p, float); p /= p.sum()
    for seed in range(4):
        rng = np.random.default_rng(100 + seed)
        def design(n):
            kk = rng.choice(8, n, p=p); a = kk * np.pi / 4; r = rng.uniform(.5, 1.5, n); return np.c_[r * np.cos(a), r * np.sin(a)]
        M0 = rng.normal(size=(d, kt)); M0[:, :2] *= gain; M1 = M0 @ np.linalg.qr(rng.normal(size=(kt, kt)))[0]
        def sess(M):
            o = {}
            for part, n in (("train", nn), ("test", 3000)):
                y = design(n); lat = np.c_[y, rng.normal(size=(n, kt - 2))]; x = lat @ M.T + rng.normal(0, .3, (n, d)); o[f"{part}_x"] = x - x.mean(0); o[f"{part}_y"] = y * 200
            return o
        res, dg = w.eval_pair_latent(sess(M0), sess(M1), ks=(6,), seed=seed)
        print(f"{name:26s} seed {seed}: global r {res['own6_global']['pearson_r']:+.2f}  oracle r {res['own6_oracle']['pearson_r']:+.2f}  plane cos {dg['own6_planecos_min']:.2f}  plane+orientation dist {dg['own6_planedist']:.2f}")
