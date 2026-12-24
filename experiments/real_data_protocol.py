"""TEMPLATE (not run on real data): ambiguity index of day-to-day latent alignment for a given task configuration.
Inputs: Zref = reference whitened intent/velocity samples for the task configuration (n x 2), Zhat = whitened
neural-latent estimates for a later session (m x 2). Output: score profile over O(2) and an ambiguity index =
(best score - best score >20 degrees away from the best) / m  [nats per sample]. Prediction (see paper, Section 6):
index ~ 0 for symmetric fixed layouts (radial-8, grid) and for isotropic random-target sessions at the population level (finite samples give small positive values by chance); clearly > 0 only for fixed asymmetric layouts or skewed visit frequencies.
Self-test on synthetic data: python experiments/real_data_protocol.py"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from scipy.ndimage import gaussian_filter
from bcisym import Design2D, regular_angles, irregular_angles, estimate_Q_2d


def grid_from_samples_2d(Zref, L=4.0, ng=161, noise=0.15):
    edges = np.linspace(-L, L, ng + 1); dx = edges[1] - edges[0]
    H, _, _ = np.histogram2d(Zref[:, 0], Zref[:, 1], bins=[edges, edges])
    p = gaussian_filter(H, sigma=noise / dx, mode="constant"); p = p / (p.sum() * dx * dx)
    return dict(logp=np.log(p + 1e-6), L=L, dx=dx)


def ambiguity_index(Zhat, grid, step_deg=2):
    Q, v = estimate_Q_2d(Zhat, grid, step_deg=step_deg, return_scores=True)
    K = len(v) // 2; ang = np.tile(np.arange(0, 360, step_deg), 2)[: len(v)]
    k = int(np.argmax(v)); sgn = k // K
    same = np.arange(len(v)) // K == sgn
    far = np.abs(((ang - ang[k] + 180) % 360) - 180) > 20
    other = v[~(same & ~far) ].max()                      # best candidate that is not a near-neighbour of the optimum
    return float((v[k] - other) / len(Zhat))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for name, ang in [("radial-8 (symmetric)", regular_angles(8)), ("random-8 (asymmetric)", irregular_angles(8, 3))]:
        d = Design2D(ang); Zref = d.sample_z(50_000, rng); g = grid_from_samples_2d(Zref)
        idx = []
        for _ in range(20):
            ph = rng.uniform(0, 2 * np.pi); Q = np.array([[np.cos(ph), -np.sin(ph)], [np.sin(ph), np.cos(ph)]])
            Zh = d.sample_z(400, rng) @ Q.T + 0.1 * rng.normal(size=(400, 2)); idx.append(ambiguity_index(Zh, g))
        print(name, "mean ambiguity index (nats/sample):", round(float(np.mean(idx)), 4))
