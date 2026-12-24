"""Intent-distribution designs for a BCI interface (whitened latent intent z, E z = 0, Cov z = I).
Intent u = r * (cos th, sin th); th ~ mixture of von Mises around target angles; r ~ U[rmin, rmax].
The *design* (angles, visit frequencies, concentration) is chosen by the interface designer and is known to the decoder."""
import numpy as np
from scipy.special import i0e

LOG_2PIE_D2 = 1.0 + np.log(2 * np.pi)          # entropy of N(0, I_2) in nats


def regular_angles(m, offset=0.0):
    return offset + 2 * np.pi * np.arange(m) / m


def irregular_angles(m, seed=0, jitter=0.35):
    rng = np.random.default_rng(seed)
    base = regular_angles(m)
    return np.sort(base + rng.uniform(-jitter, jitter, m) * (2 * np.pi / m))


def skew_weights(m, eps):
    """Visit-frequency skew on a fixed geometry: p_i proportional to 1 + eps * c_i with distinct c_i in [-1, 1]."""
    c = ((np.arange(m) * 0.6180339887) % 1.0) * 2 - 1
    w = 1 + eps * c
    return w / w.sum()


def dihedral(m):
    """Dihedral group D_m (rotations by 2 pi k/m and reflections), as 2x2 orthogonal matrices."""
    G = []
    for k in range(m):
        ph = 2 * np.pi * k / m; c, s = np.cos(ph), np.sin(ph)
        for sg in (1, -1):
            G.append(np.array([[c, -s * sg], [s, c * sg]]))
    return G


class Design2D:
    def __init__(self, angles, weights=None, kappa=20.0, rmin=0.6, rmax=1.4, seed=0, n_norm=400_000):
        self.a = np.asarray(angles, float)
        m = len(self.a)
        self.p = np.ones(m) / m if weights is None else np.asarray(weights, float) / np.sum(weights)
        self.kappa, self.rmin, self.rmax = kappa, rmin, rmax
        rng = np.random.default_rng(seed)
        U = self._sample_u(n_norm, rng)
        self.mu = U.mean(0)
        w, V = np.linalg.eigh(np.cov(U.T))
        self.Wh = V @ np.diag(w ** -0.5) @ V.T
        self.Whinv = np.linalg.inv(self.Wh)
        self.logdet_Wh = float(np.log(np.linalg.det(self.Wh)))

    def _sample_u(self, n, rng):
        i = rng.choice(len(self.a), size=n, p=self.p)
        th = self.a[i] + rng.vonmises(0.0, self.kappa, size=n)
        r = rng.uniform(self.rmin, self.rmax, size=n)
        return np.c_[r * np.cos(th), r * np.sin(th)]

    def sample_z(self, n, rng):
        return (self._sample_u(n, rng) - self.mu) @ self.Wh.T

    def logp_u(self, u):
        r = np.hypot(u[:, 0], u[:, 1]); th = np.arctan2(u[:, 1], u[:, 0])
        g = np.zeros(len(u))
        for ai, pi in zip(self.a, self.p):
            g += pi * np.exp(self.kappa * (np.cos(th - ai) - 1)) / (2 * np.pi * i0e(self.kappa))
        f = np.where((r >= self.rmin) & (r <= self.rmax), 1.0 / (self.rmax - self.rmin), 0.0)
        with np.errstate(divide="ignore"):
            return np.log(g * f / np.maximum(r, 1e-12))

    def logp_z(self, z):
        return self.logp_u(z @ self.Whinv.T + self.mu) - self.logdet_Wh

    def component_logp_z(self, z):
        """(n, m) log-densities (in whitened z-space) of each target component taken with weight 1."""
        u = z @ self.Whinv.T + self.mu
        r = np.hypot(u[:, 0], u[:, 1]); th = np.arctan2(u[:, 1], u[:, 0])
        f = np.where((r >= self.rmin) & (r <= self.rmax), 1.0 / (self.rmax - self.rmin), 0.0)
        out = np.empty((len(z), len(self.a)))
        for i, ai in enumerate(self.a):
            g = np.exp(self.kappa * (np.cos(th - ai) - 1)) / (2 * np.pi * i0e(self.kappa))
            with np.errstate(divide="ignore"):
                out[:, i] = np.log(g * f / np.maximum(r, 1e-12)) - self.logdet_Wh
        return out

    def negentropy(self, n=200_000, seed=1):
        """J(P) = D(P || N(0, I)) = h(N(0,I)) - h(P) in nats (valid because Cov z = I)."""
        z = self.sample_z(n, np.random.default_rng(seed))
        return float(LOG_2PIE_D2 + np.mean(self.logp_z(z)))

    def target_entropy_bits(self):
        return float(-(self.p * np.log2(self.p)).sum())

    def sym_info(self, G, n=200_000, seed=4):
        """A_G(P) = D(P || avg_G P): information (nats) by which P breaks the symmetry group G (finite)."""
        z = self.sample_z(n, np.random.default_rng(seed))
        lp = self.logp_z(z)
        lavg = np.logaddexp.reduce(np.stack([self.logp_z(z @ g) for g in G]), axis=0) - np.log(len(G))
        return float(np.mean(lp - lavg))

    def h2_group_list(self, G, n=30_000, seed=5):
        """H^2(P, g#P) for every non-identity g in G (noise-free law)."""
        z = self.sample_z(n, np.random.default_rng(seed))
        lp = self.logp_z(z)
        return [1.0 - float(np.mean(np.exp(0.5 * (self.logp_z(z @ g) - lp)))) for g in G if not np.allclose(g, np.eye(2))]

    def max_h2_group(self, G, n=30_000, seed=5):
        """max over non-identity g in G of H^2(P, g#P) (the ambiguous modes)."""
        z = self.sample_z(n, np.random.default_rng(seed))
        lp = self.logp_z(z)
        best = 0.0
        for g in G:
            if np.allclose(g, np.eye(2)):
                continue
            best = max(best, 1.0 - float(np.mean(np.exp(0.5 * (self.logp_z(z @ g) - lp)))))
        return best

    def max_hellinger2(self, n=20_000, step_deg=2, seed=2):
        """max over Q in O(2) of H^2(P, Q#P) = 1 - min_Q BC(P, Q#P), BC = E_P sqrt(p(Q^T z)/p(z))."""
        z = self.sample_z(n, np.random.default_rng(seed))
        lp = self.logp_z(z)
        best = 1.0
        for s in (1, -1):
            for ph in np.deg2rad(np.arange(0, 360, step_deg)):
                c, sn = np.cos(ph), np.sin(ph)
                Q = np.array([[c, -sn * s], [sn, c * s]])      # R(ph) @ diag(1, s)
                bc = np.mean(np.exp(0.5 * (self.logp_z(z @ Q) - lp)))
                best = min(best, bc)
        return float(1.0 - best)


class Design3D:
    """Targets = unit directions a_i in R^3 (noise: normalized a_i + sigma*g), radius U[rmin, rmax]; whitened."""
    def __init__(self, dirs, weights=None, sigma=0.2, rmin=0.6, rmax=1.4, seed=0):
        d = np.asarray(dirs, float)
        self.a = d / np.linalg.norm(d, axis=1, keepdims=True)
        m = len(self.a)
        self.p = np.ones(m) / m if weights is None else np.asarray(weights, float) / np.sum(weights)
        self.sigma, self.rmin, self.rmax = sigma, rmin, rmax
        rng = np.random.default_rng(seed)
        U = self._sample_u(400_000, rng)
        self.mu = U.mean(0)
        w, V = np.linalg.eigh(np.cov(U.T))
        self.Wh = V @ np.diag(w ** -0.5) @ V.T

    def _sample_u(self, n, rng):
        i = rng.choice(len(self.a), size=n, p=self.p)
        v = self.a[i] + self.sigma * rng.normal(size=(n, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        return v * rng.uniform(self.rmin, self.rmax, size=(n, 1))

    def sample_z(self, n, rng):
        return (self._sample_u(n, rng) - self.mu) @ self.Wh.T
