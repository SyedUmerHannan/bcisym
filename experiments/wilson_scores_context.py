"""Context from the PUBLISHED methods: reads the authors' precomputed offline session-pair scores (T5/methods/{HMM,Stabilizer,HMM-Stabilizer,ADAN}/test/*) and summarizes the
fraction of supervised-recalibration performance each method reaches (as in their Figure 3), overall, by days apart, and for pairs among a chosen set of session dates
(default: the 2021 radial-8 sessions used in this project). No code of theirs is run; only numpy and pandas are needed.
Hyperparameters are pruned to the optima used in their Figure 3 notebook.
Usage: python experiments/wilson_scores_context.py --root .../PRITpaper2025 --out OUT [--dates-from-dir .../raw_data/new]"""
import os, re, glob, argparse, pickle
import numpy as np
import pandas as pd

PRUNE = {"HMM": {"kappa": 2, "inflection": 70, "exp": 0.5}, "Stabilizer": {"model": "FactorAnalysis", "n_components": 6, "B": 160, "thresh": 0.01},
         "HMM-Stabilizer": None, "ADAN": {"batch_size": 16, "g_lr": 5e-6, "d_lr": 5e-6}}
KEEP = ["file", "days_apart", "pearson_r", "R2_score", "norecal_pearson_r", "norecal_R2_score", "meanrecal_pearson_r", "meanrecal_R2_score", "suprecal_pearson_r", "suprecal_R2_score"]

def load_dicts(path):
    try: obj = np.load(path, allow_pickle=True)
    except Exception:
        try: obj = pickle.load(open(path, "rb"))
        except Exception: return []
    out = []
    for d in np.atleast_1d(obj):
        if isinstance(d, dict): out.append(d)
    return out

def load_method(root, method):
    rows = []
    for f in glob.glob(os.path.join(root, "T5", "methods", method, "test", "*")):
        for d in load_dicts(f):
            r = {k: v for k, v in d.items() if np.ndim(v) == 0 and not isinstance(v, (list, dict))}; rows.append(r)
    df = pd.DataFrame(rows)
    if df.empty: return df
    pr = PRUNE.get(method)
    if pr:
        for k, v in pr.items():
            if k in df.columns: df = df[df[k].apply(lambda x: (abs(float(x) - v) <= 1e-9 * max(1, abs(v))) if not isinstance(v, str) else (str(x) == v))]
    return df.sort_values("file").reset_index(drop=True)

def dates_of(path): return re.findall(r"(\d{4}\.\d{2}\.\d{2})", path)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True); ap.add_argument("--dates-from-dir", default=None); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); frames = {}
    for m in PRUNE:
        df = load_method(a.root, m); frames[m] = df; print(f"{m}: {len(df)} pair scores after pruning" + ("" if len(df) else "  (no test files found)"))
    base = frames.get("HMM") if len(frames.get("HMM", [])) else next((d for d in frames.values() if len(d)), None)
    if base is None: raise SystemExit("no method score files found under " + a.root)
    paired = base[[c for c in KEEP if c in base.columns]].copy()
    for m, df in frames.items():
        if len(df): paired = paired.merge(df[["file", "pearson_r", "R2_score"]].rename(columns={"pearson_r": f"{m}_pearson_r", "R2_score": f"{m}_R2_score"}), on="file", how="left")
    paired = paired[~paired["file"].str.contains("2018.04.09")]                                   # the authors drop this day (electrical artifact)
    paired["dates"] = paired["file"].apply(dates_of); paired.to_csv(os.path.join(a.out, "wilson_scores_pairs.csv"), index=False)
    ours = set()
    if a.dates_from_dir:
        for f in glob.glob(os.path.join(a.dates_from_dir, "**", "t5.*.mat"), recursive=True): ours.add(".".join(re.findall(r"t5\.(\d{4})\.(\d{2})\.(\d{2})", os.path.basename(f))[0]))
    groups = {"all pairs": np.ones(len(paired), bool)}
    groups["<= 30 days apart"] = (paired["days_apart"] <= 30).values; groups["31-90 days"] = ((paired["days_apart"] > 30) & (paired["days_apart"] <= 90)).values; groups["> 90 days"] = (paired["days_apart"] > 90).values
    if ours: groups[f"both sessions among the {len(ours)} project sessions"] = paired["dates"].apply(lambda d: len(d) >= 2 and d[0] in ours and d[1] in ours).values
    rows = []
    fields = ["norecal", "meanrecal"] + [m for m in PRUNE if len(frames[m])]
    for gname, mask in groups.items():
        sub = paired[mask]
        for metric in ("pearson_r", "R2_score"):
            for fld in fields:
                col = f"{fld}_{metric}"
                if col not in sub.columns or sub.empty: continue
                frac = np.maximum(sub[col] / sub[f"suprecal_{metric}"], 0).replace([np.inf, -np.inf], np.nan).dropna()
                if len(frac): rows.append(dict(group=gname, metric=metric, method=fld, n_pairs=len(frac), median_fraction_of_supervised=round(float(frac.median()), 3), q25=round(float(frac.quantile(.25)), 3), q75=round(float(frac.quantile(.75)), 3)))
    summ = pd.DataFrame(rows); summ.to_csv(os.path.join(a.out, "wilson_scores_summary.csv"), index=False)
    print("\nFraction of supervised-recalibration performance (median, IQR), pearson_r:")
    print(summ[summ.metric == "pearson_r"].pivot_table(index="method", columns="group", values="median_fraction_of_supervised").round(2).to_string())
    print("\npair counts per group:", {g: int(m.sum()) for g, m in groups.items()})
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 3.6)); data = []; labels = []
        for fld in fields:
            col = f"{fld}_pearson_r"
            if col in paired.columns: data.append(np.maximum(paired[col] / paired["suprecal_pearson_r"], 0).replace([np.inf, -np.inf], np.nan).dropna().values); labels.append(fld)
        (ax.boxplot(data, tick_labels=labels, showfliers=False) if tuple(int(x) for x in matplotlib.__version__.split(".")[:2]) >= (3, 9) else ax.boxplot(data, labels=labels, showfliers=False)); ax.set_ylabel("fraction of supervised recalibration (Pearson r)"); plt.xticks(rotation=20); plt.tight_layout(); plt.savefig(os.path.join(a.out, "wilson_scores_context.png"), dpi=140)
    except Exception as e: print("plot failed:", e)

if __name__ == "__main__":
    main()
