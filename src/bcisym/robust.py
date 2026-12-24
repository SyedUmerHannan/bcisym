"""Design under changed visit frequencies.  The decoder keeps the nominal density p0; the user's frequencies become
p_i exp(sigma xi_i) (renormalised) and whitening uses the data's own (changed) covariance.
Large-sample criterion (quasi-maximum likelihood): L(g) = E_w log p0(g^T z); the estimate is within tolerance of the truth
iff  M = max_{g near e} L(g) - max_{g far} L(g) > 0."""
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.special import i0e
from .designs import Design2D
from .align import make_grid_2d, _cands2
from .composite import NEAR_DEG

NG, L, NOISE, STEP = 101, 4.0, 0.1, 2
_xs = np.linspace(-L, L, NG)
_pts = np.stack(np.meshgrid(_xs, _xs, indexing="ij"), -1).reshape(-1, 2)
_Qs = _cands2(STEP)
_ang = np.tile(np.arange(0, 360, STEP), 2)
NEAR = (np.repeat([1, -1], len(_ang) // 2) == 1) & (np.abs((_ang + 180) % 360 - 180) <= NEAR_DEG)


def rotated(values, dx):
    """(K, N) matrix of a grid function evaluated at g^T z for every candidate g and grid point z."""
    out = np.empty((len(_Qs), len(_pts)), np.float32)
    for k, Q in enumerate(_Qs):
        idx = (_pts @ Q + L) / dx
        out[k] = map_coordinates(values, [idx[:, 0], idx[:, 1]], order=1, mode="nearest")
    return out


def perturbed(d, xi, sigma):
    return Design2D(d.a, d.p * np.exp(sigma * xi), kappa=d.kappa, n_norm=100_000, seed=0)


def law(d):
    g = make_grid_2d(d, L=L, ng=NG, noise=NOISE)
    return g, (g["p"].ravel() * g["dx"] ** 2).astype(np.float32)


def mismatch_margins(d, draws):
    """M for each (xi, sigma) in draws."""
    g0, _ = law(d); R = rotated(g0["logp"], g0["dx"])
    out = []
    for xi, s in draws:
        Lg = R @ law(perturbed(d, xi, s))[1]
        out.append(float(Lg[NEAR].max() - Lg[~NEAR].max()))
    return np.array(out)


def h2_margins(d, draws):
    """Smallest H^2 to a far image of the perturbed law itself (assumes the decoder KNOWS that law)."""
    out = []
    for xi, s in draws:
        g, _ = law(perturbed(d, xi, s))
        R = rotated(np.sqrt(g["p"]), g["dx"])
        bc = R @ (np.sqrt(g["p"].ravel()).astype(np.float32) * g["dx"] ** 2)
        out.append(float(1.0 - bc[~NEAR].max()))
    return np.array(out)


def target_error(d, n=200_000, seed=0):
    """Bayes error of identifying the intended target from the noisy direction (as in Table S3)."""
    rng = np.random.default_rng(seed)
    i = rng.choice(len(d.a), size=n, p=d.p); th = d.a[i] + rng.vonmises(0, d.kappa, n)
    post = d.p * np.exp(d.kappa * (np.cos(th[:, None] - d.a) - 1)) / i0e(d.kappa)
    return float((post.argmax(1) != i).mean())


def min_gap_deg(angles):
    a = np.sort(np.mod(angles, 2 * np.pi))
    return float(np.degrees(np.diff(np.r_[a, a[0] + 2 * np.pi]).min()))
