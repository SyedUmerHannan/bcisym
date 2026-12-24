"""Designed target layouts emulated on the Sabes reaching sessions (many reaches per direction, temporal order kept), with the plane finders of steps 5-9.

Question: step 9 (T5, whole trials resampled to the irregular five-direction layout) was confounded by ~10 trials per direction. Self-paced reaching gives ~500 reaches per session, i.e. roughly 30 distinct reaches per
direction in each half of a session after sectoring into eight directions (about 3x the T5 sessions; the output reports the median actual count), all with intact within-reach dynamics. This is a moderate, not a
decisive, increase in samples: if the finders still fail, the sample count is less likely to be the whole story; if they succeed under irregular5 and not under uniform8, the designed-statistics idea works on real
recordings at this sample size. Pooling more sessions of the reference (A) is not needed: only B's unlabeled training half drives the label-free search.

Layouts (reach direction = direction of the mean target-minus-cursor vector over the first quarter of the reach, within +-halfwidth of a listed direction, directions in units of 45 degrees):
  natural     all reaches, unchanged (grid targets: the distribution of displacements is symmetric by construction, so the orientation should not be identifiable)
  uniform8    eight directions equally often (symmetric control)
  irregular5  directions 0, 1, 2, 5, 7 equally often (no rotational or reflection symmetry), as in steps 8 and 9
Reaches are resampled with replacement, train and test separately. Mean and supervised recalibration are recomputed on every layout.

Per pair (A earlier, B later, same monkey, at most --max-days apart; channels in common by name): baselines, then the finders on B's unlabeled training data:
  density (--density), temporal and combined (default), plus the orientation diagnostic (--orient: plane from labels, orientation from the density).

Usage:  python experiments/sabes_designed_layout.py --data-dir DIR --out OUT [--monkey indy] [--max-days 90] [--designs natural uniform8 irregular5] [--ks 4 6] [--max-pairs N] [--pair-stride K] [--density] [--orient]
Smoke test with synthetic sessions (no data needed):  python experiments/sabes_designed_layout.py --selftest
"""
import os, sys, glob, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src")); sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
from sabes_data import session_arrays_sabes, build_pairs, restrict, days_between, file_info
from wilson_latent_alignment import eval_pair_latent, local_baselines
from latent_plane_finders import eval_pair_temporal, eval_pair_orientation

DESIGNS = {"natural": None, "uniform8": tuple(range(8)), "irregular5": (0, 1, 2, 5, 7)}


def emulate_design_reaches(S, dirs, seed, halfwidth=22.5, per_dir=None, min_trials=8, head=0.25):
    """Whole reaches resampled (with replacement) so that the start direction takes only the listed directions, equally often; temporal order inside every reach is kept. Returns (dict, counts) or (None, counts) when a direction has
    fewer than `min_trials` reaches in train or test. With halfwidth 22.5 this is the same sector rule as emulate_design_trials of step 9."""
    rng = np.random.default_rng(seed); out = {"date": S["date"]}; counts = {}
    for part in ("train", "test"):
        lens = np.asarray(S[f"{part}_lens"]); st = np.concatenate([[0], np.cumsum(lens)]); X, Y = np.asarray(S[f"{part}_x"]), np.asarray(S[f"{part}_y"], dtype=np.float64)
        ang = np.array([np.degrees(np.arctan2(*Y[st[i]:st[i] + max(1, int(round(head * lens[i])))].mean(0)[::-1])) for i in range(len(lens))])
        sel = [np.where(np.abs((ang - 45.0 * k + 180) % 360 - 180) <= halfwidth)[0] for k in dirs]; cnt = [len(s) for s in sel]; counts[part] = cnt
        if min(cnt) < min_trials: return None, counts
        n = per_dir or max(min_trials, int(np.median(cnt))); idx = np.concatenate([rng.choice(s, n, replace=True) for s in sel]); rng.shuffle(idx)
        out[f"{part}_x"] = np.concatenate([X[st[i]:st[i + 1]] for i in idx]); out[f"{part}_y"] = np.concatenate([Y[st[i]:st[i + 1]] for i in idx]); out[f"{part}_lens"] = lens[idx].astype(np.int32)
    return out, counts


def run(a):
    os.makedirs(a.out, exist_ok=True); files = sorted(glob.glob(os.path.join(a.data_dir, "*.mat")), key=lambda p: (file_info(p)["monkey"], file_info(p)["date"], file_info(p)["run"]))
    if a.monkey != "all": files = [f for f in files if file_info(f)["monkey"] == a.monkey]
    if a.max_files: files = files[: a.max_files]
    print(f"{len(files)} files", flush=True); sess = []
    for f in files:
        t0 = time.time()
        try: S = session_arrays_sabes(f, bin_ms=a.bin_ms, sigma_bins=a.sigma, areas=tuple(a.areas), lag_bins=a.lag_bins)
        except Exception as e: print(f"  skipped {os.path.basename(f)}: {type(e).__name__}: {e}", flush=True); continue
        if S is None: print(f"  skipped {os.path.basename(f)}: no usable reaches", flush=True); continue
        sess.append(S); print(f"  {os.path.basename(f)}: {S['n_reaches']} reaches, {len(S['chan_names'])} channels, {S['train_x'].shape[0] + S['test_x'].shape[0]} bins ({time.time() - t0:.0f}s)", flush=True)
    pairs = build_pairs(sess, max_days=a.max_days)[:: a.pair_stride]
    if a.max_pairs: pairs = pairs[: a.max_pairs]
    print(f"{len(pairs)} pairs within {a.max_days} days; layouts {a.designs}", flush=True); rows, t0, skips = [], time.time(), {d: 0 for d in a.designs}
    for i, (SA, SB, common) in enumerate(pairs):
        A0, B0 = restrict(SA, common), restrict(SB, common)
        for dn in a.designs:
            if DESIGNS[dn] is None: A, B, cA, cB = A0, B0, {}, {}
            else:
                A, cA = emulate_design_reaches(A0, DESIGNS[dn], seed=i, halfwidth=a.halfwidth, min_trials=a.min_trials); B, cB = emulate_design_reaches(B0, DESIGNS[dn], seed=10000 + i, halfwidth=a.halfwidth, min_trials=a.min_trials)
                if A is None or B is None: skips[dn] += 1; continue
            base = local_baselines(A, B); res, diag = {}, {}
            if a.density: r_, d_ = eval_pair_latent(A, B, ks=a.ks, n_starts=a.starts); res.update(r_); diag.update(d_)
            r_, d_ = eval_pair_temporal(A, B, ks=a.ks, n_starts=a.starts, taus=tuple(a.taus)); res.update(r_); diag.update(d_)
            if a.orient: r_, d_ = eval_pair_orientation(A, B, ks=a.ks); res.update(r_); diag.update(d_)
            row = dict(design=dn, monkey=SA["monkey"], A=SA["date"], B=SB["date"], days_apart=days_between(SA["date"], SB["date"]), n_channels=len(common), n_reach_train_B=len(B["train_lens"]),
                       reaches_per_dir_trainB=int(np.median(cB["train"])) if cB else int(len(B["train_lens"])), **diag)
            for m, s in base.items():
                for kk, v in s.items(): row[f"{m}_{kk}"] = v
            for m, s in res.items():
                for kk, v in s.items(): row[f"{m}_{kk}"] = v
            rows.append(row)
        if i % 5 == 0: print(f"  pair {i + 1}/{len(pairs)} {SA['date']} -> {SB['date']}  ({time.time() - t0:.0f}s)", flush=True)
        if i % 25 == 24: pd.DataFrame(rows).to_csv(os.path.join(a.out, f"sabes{a.tag}_pairs_partial.csv"), index=False)
    if not rows: raise SystemExit(f"no pair could be evaluated; layout skips {skips}")
    df = pd.DataFrame(rows); df.to_csv(os.path.join(a.out, f"sabes{a.tag}_pairs.csv"), index=False); print("layout skips (too few reaches in a direction):", skips, flush=True)
    return summarize(df, a.out, a.ks, a.tag)


GROUPS = {"same day": lambda d: d.days_apart == 0, "1-30 days": lambda d: (d.days_apart >= 1) & (d.days_apart <= 30), "31-90 days": lambda d: (d.days_apart > 30) & (d.days_apart <= 90), "all pairs": lambda d: d.days_apart >= 0}


def summarize(df, out, ks, tag=""):
    meths = ["meanrecal"] + [f"own{k}_{v}" for k in ks for v in ("global", "planeorient", "temporal", "temporal_planeorient", "combined", "combined_planeorient", "oracle", "oracleplane_density")]
    rows = []
    for dn in df.design.unique():
        for g, f in GROUPS.items():
            sub = df[(df.design == dn) & f(df)]
            if sub.empty: continue
            for metric in ("pearson_r", "R2_score"):
                for m in meths:
                    c = f"{m}_{metric}"
                    if c not in sub: continue
                    fr = np.maximum(sub[c] / sub[f"suprecal_{metric}"], 0).replace([np.inf, -np.inf], np.nan).dropna()
                    rows.append(dict(design=dn, group=g, n=len(fr), metric=metric, method=m, median_fraction_of_supervised=round(float(fr.median()), 3), q25=round(float(fr.quantile(.25)), 3), q75=round(float(fr.quantile(.75)), 3)))
            for k in ks:
                for fn in ("global", "temporal", "combined"):
                    rc = f"own{k}_recovered" if fn == "global" else f"own{k}_{fn}_recovered"; pc = f"own{k}_planecos_min" if fn == "global" else f"own{k}_{fn}_planecos_min"
                    if rc in sub: rows += [dict(design=dn, group=g, n=len(sub), metric="recovery", method=f"own{k}_{fn} plane within 0.6 of oracle", median_fraction_of_supervised=round(float(sub[rc].mean()), 3)),
                                           dict(design=dn, group=g, n=len(sub), metric="planecos", method=f"own{k}_{fn} median min principal cosine", median_fraction_of_supervised=round(float(sub[pc].median()), 3))]
                if f"own{k}_orient_ok" in sub:
                    rows += [dict(design=dn, group=g, n=len(sub), metric="orientation", method=f"own{k} orientation within 22.5 deg, no reflection", median_fraction_of_supervised=round(float(sub[f"own{k}_orient_ok"].mean()), 3)),
                             dict(design=dn, group=g, n=len(sub), metric="orientation", method=f"own{k} orientation reflection rate", median_fraction_of_supervised=round(float(sub[f"own{k}_orient_reflection"].mean()), 3))]
    s = pd.DataFrame(rows); s.to_csv(os.path.join(out, f"sabes{tag}_summary.csv"), index=False); pd.set_option("display.width", 220)
    g0 = "all pairs"
    for met in ("pearson_r", "R2_score"):
        t = s[(s.metric == met) & (s.group == g0)].pivot_table(index="method", columns="design", values="median_fraction_of_supervised"); print(f"\nFraction of supervised recalibration ({met}, median, {g0}):\n", t.reindex([m for m in meths if m in t.index]).round(2).to_string())
    t = s[s.metric.isin(["recovery", "planecos", "orientation"]) & (s.group == g0)].pivot_table(index=["metric", "method"], columns="design", values="median_fraction_of_supervised"); print(f"\nPlane recovery, principal cosine and orientation ({g0}):\n", t.round(2).to_string())
    print("\npairs per layout:", df.groupby("design").size().to_dict(), "| median reaches per designed direction in B's training half:", df.groupby("design").reaches_per_dir_trainB.median().to_dict())
    return s


def selftest():
    import tempfile, subprocess
    d = tempfile.mkdtemp(); subprocess.check_call([sys.executable, os.path.join(HERE, "sabes_data.py"), "mock", "--out", d, "--sessions", "3", "--minutes", "6"])
    ns = argparse.Namespace(data_dir=d, out=d + "/out", monkey="indy", max_files=None, bin_ms=20.0, sigma=2.0, areas=["M1"], lag_bins=0, max_days=90, pair_stride=1, max_pairs=2, designs=["natural", "uniform8", "irregular5"], halfwidth=22.5, min_trials=8, ks=[4, 6], starts=4,
                            taus=[1, 2, 4, 8, 14, 22], density=True, orient=True, tag="_selftest")
    s = run(ns)
    r = lambda dn, m: s[(s.design == dn) & (s.group == "all pairs") & (s.metric == "pearson_r") & (s.method == m)].median_fraction_of_supervised.iloc[0]
    print("\nselftest: irregular5 own6_oracle", r("irregular5", "own6_oracle"), "| combined", r("irregular5", "own6_combined"), "| meanrecal", r("irregular5", "meanrecal"))
    assert r("irregular5", "own6_oracle") > 0.8, "oracle orthogonal map should recover most of supervised on the mock sessions"
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir"); ap.add_argument("--out"); ap.add_argument("--monkey", default="indy", choices=["indy", "loco", "all"]); ap.add_argument("--max-files", type=int, default=None); ap.add_argument("--max-days", type=float, default=90)
    ap.add_argument("--bin-ms", type=float, default=20.0); ap.add_argument("--sigma", type=float, default=2.0, help="causal Gaussian smoothing, bins"); ap.add_argument("--areas", nargs="+", default=["M1"], help="M1 and/or S1 channels (by name prefix)"); ap.add_argument("--lag-bins", type=int, default=0)
    ap.add_argument("--designs", nargs="+", default=["natural", "uniform8", "irregular5"], choices=list(DESIGNS)); ap.add_argument("--halfwidth", type=float, default=22.5, help="half-width (deg) of the direction sector; 22.5 reproduces the sectors of step 9")
    ap.add_argument("--min-trials", type=int, default=8); ap.add_argument("--ks", type=int, nargs="+", default=[4, 6]); ap.add_argument("--starts", type=int, default=8); ap.add_argument("--taus", type=int, nargs="+", default=[1, 2, 4, 8, 14, 22], help="lags (bins) of the temporal fingerprint; reaches last ~50 bins")
    ap.add_argument("--max-pairs", type=int, default=None); ap.add_argument("--pair-stride", type=int, default=1); ap.add_argument("--density", action="store_true", help="also run the density finder (slower)"); ap.add_argument("--orient", action="store_true", help="also the orientation diagnostic")
    ap.add_argument("--tag", default=""); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    selftest() if a.selftest else run(a)
