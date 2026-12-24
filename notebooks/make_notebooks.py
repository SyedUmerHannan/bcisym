"""Generates the step notebooks (01-11) in this folder. Usage: python notebooks/make_notebooks.py"""
import json, os, ast
HERE = os.path.dirname(os.path.abspath(__file__))
SETUP = ["import os, sys, shutil, zipfile, subprocess, glob\n",
         "from google.colab import drive\n",
         "if not os.path.isdir('/content/drive/MyDrive'): drive.mount('/content/drive', force_remount=True)\n",
         "B = '/content/drive/MyDrive/Research/Physics/BCI'; P = '/content/work/bci_symbreak'\n",
         "zipfile.ZipFile(B + '/bci_symbreak.zip').extractall('/content/work')\n",
         "subprocess.call([sys.executable, '-m', 'pip', 'install', '-q', 'h5py'])\n",
         "def run(args, cwd=P):\n",
         "    p = subprocess.Popen([sys.executable, '-u'] + args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n",
         "    for line in p.stdout: print(line, end='')\n",
         "    return p.wait()\n",
         "print('code ready in', P)\n"]
def md(*lines): return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in lines]}
def code(*lines): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": [l + "\n" for l in lines]}
def save(name, cells):
    for c in cells:
        if c["cell_type"] == "code": ast.parse("".join(c["source"]).replace("!", "#!"))
    json.dump({"cells": cells, "metadata": {"colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}, open(os.path.join(HERE, name), "w"), indent=1)

# ---------------- 01: baseline against the published methods
save("01_wilson_baseline.ipynb", [
 md("# Step 1: baseline against the published methods (Wilson et al. 2025)",
    "Results so far: the released scores are context only (they use the authors' decoders and target, and every pair of their sessions is included, with no transfer filter); **E** scores this project's alignment on exactly those pairs with their loading, splits and metrics. **A** reads the authors' repository and writes a reconnaissance file (already done). **B** summarizes their precomputed scores as context. **C** dumps their test scripts for a head-to-head. **D** (long, optional) runs their notebooks.",
    "Prerequisites: `bci_symbreak.zip` in `BCI/` on Drive; the T5 dataset and the cloned `wilson_code` repository under `BCI/data/` (from the earlier download).",
    "**Send back:** from E, `headtohead_summary.csv`, `headtohead_pairs.csv` and `reproduction_check.json` (all in `BCI/results/wilson_baseline/`)."),
 code(*SETUP),
 md("## A. Reconnaissance (a minute)"),
 code("REPO = B + '/data/wilson_code'",
      "ROOT = (glob.glob(B + '/data/**/PRITpaper2025', recursive=True) or [None])[0]",
      "print('repo:', REPO, os.path.isdir(REPO)); print('T5 root:', ROOT)",
      "OUT = B + '/results/wilson_baseline'; os.makedirs(OUT, exist_ok=True)",
      "run(['colab/wilson_recon.py', REPO, ROOT, OUT])"),
 md("## B. Context from the published methods (seconds, nothing of theirs is run)",
    "Reads the authors' precomputed offline session-pair scores for HMM, Stabilizer, HMM-Stabilizer and ADAN (T5/methods/*/test) and reports the fraction of supervised-recalibration performance each reaches, overall, by days apart, and for pairs among the 2021 radial-8 sessions used in this project. This anchors our end-to-end results against published numbers (different pipeline and metric, so it is context, not a head-to-head)."),
 code("run(['experiments/wilson_scores_context.py', '--root', ROOT, '--out', OUT, '--dates-from-dir', ROOT + '/T5/raw_data/new'])",
      "import pandas as pd",
      "from IPython.display import Image, display",
      "display(pd.read_csv(OUT + '/wilson_scores_summary.csv')); display(Image(OUT + '/wilson_scores_context.png'))"),
 md("## C. Second reconnaissance (a minute): the authors' test scripts and helpers in full",
    "This is what is needed to wrap this project's alignment as one more method evaluated with the authors' own data loading and scoring (a true head-to-head). **Send back** `wilson_recon2.txt`."),
 code("run(['colab/wilson_recon2.py', REPO, OUT])"),
 md("### C2. Third reconnaissance (a minute): how the authors build the session-pair data",
    "Prints the cells of their dataset-building notebook, the `DataStruct` loader and `getBlockConstraints`, which fix the pair selection (none: `min_r = -inf`, `max_ndays = inf`), splits and preprocessing."),
 code("run(['colab/wilson_recon3.py', REPO, OUT])"),
 md("## D. Run the authors' notebooks (optional, long; not needed for B and C)",
    "Builds a Python 3.9 environment with `uv` (5-10 minutes, reused within a runtime) and executes the notebooks' code cells directly with that interpreter, without a Jupyter kernel, continuing past cell errors. Printed output and errors go to `BCI/results/wilson_baseline/*.log`; figures that the notebooks save go to `.../figures`. Rich notebook outputs (inline images) are not kept."),
 code("NOTEBOOKS = ['Figure1_NeuralDriftCharacteristics.ipynb', 'Fig_3_and_Supp_Figs_3_4.ipynb']   # edit to run fewer or more",
      "run(['colab/run_wilson_notebooks.py', REPO, ROOT, OUT, '--env', 'uv39', '--notebooks'] + NOTEBOOKS)"),
 md("## E. Head-to-head on the authors' pairs (about 10 minutes; needs the Python 3.9 environment of D, built here if absent)",
    "Rebuilds the authors' session pairs and train/test split with their own `DataStruct`, `getTrainTest` and block constraints (settings of `make_T5_optimization_dataset.ipynb`), recomputes no / mean / supervised recalibration, adds this project's label-free alignment (global search, continuity-restricted search, whitening only, and an oracle rotation as ceiling), and merges the released HMM / Stabilizer / HMM-Stabilizer / ADAN scores for the same pairs. First it prints a reproduction check: our recomputed baselines against the released ones.",
    "Smoke test first: set `MAXP = 5`; then `MAXP = None` for the full run. **Send back** `headtohead_summary.csv`, `headtohead_pairs.csv`, `reproduction_check.json`."),
 code("MAXP = 5   # None for all pairs",
      "args = ['colab/run_headtohead.py', REPO, ROOT, OUT, '--wilson-pairs', OUT + '/wilson_scores_pairs.csv'] + (['--max-pairs', str(MAXP)] if MAXP else [])",
      "run(args)",
      "import pandas as pd; display(pd.read_csv(OUT + '/headtohead_summary.csv'))"),
])

# ---------------- 04: R2-fair rerun of the head-to-head (subset)
save("04_wilson_r2_rerun.ipynb", [
 md("# Step 4: head-to-head rerun with decoder-scale outputs (fair R2)",
    "The first full run rescaled our aligned output to the reference session's target covariance, which penalizes R2 (not Pearson r). This rerun adds variants that return the aligned output in the reference decoder's own output units (`dec_global`, `dec_continuity`, `dec_whiten_only`, `dec_oracle_rotation`), with the reference density taken from the reference decoder's own output on its own session. It runs the pairs at most 90 days apart plus the 2021 project pairs (about 600 pairs, roughly 40-60 minutes after loading) and reports Pearson r and R2 next to the released scores.",
    "Prerequisites: `bci_symbreak.zip` (updated), the T5 data and `wilson_code` under `BCI/data/`, and `results/wilson_baseline/wilson_scores_pairs.csv` from notebook 01.",
    "Smoke test first (`MAXP = 5`), then `MAXP = None`. **Send back** `headtohead_r2_summary.csv`, `headtohead_r2_pairs.csv`, `reproduction_check_r2.json`."),
 code(*SETUP),
 code("REPO = B + '/data/wilson_code'; ROOT = (glob.glob(B + '/data/**/PRITpaper2025', recursive=True) or [None])[0]; OUT = B + '/results/wilson_baseline'; os.makedirs(OUT, exist_ok=True)",
      "print('repo', os.path.isdir(REPO), '| root', ROOT, '| pairs csv', os.path.exists(OUT + '/wilson_scores_pairs.csv'))"),
 code("MAXP = 5   # None for the full subset",
      "args = ['colab/run_headtohead.py', REPO, ROOT, OUT, '--wilson-pairs', OUT + '/wilson_scores_pairs.csv', '--max-days', '90', '--include-project', '--tag', '_r2'] + (['--max-pairs', str(MAXP)] if MAXP else [])",
      "run(args)",
      "import pandas as pd; s = pd.read_csv(OUT + '/headtohead_r2_summary.csv'); display(s[s.metric.isin(['pearson_r', 'R2_score'])].pivot_table(index=['metric', 'method'], columns='group', values='median_fraction_of_supervised').round(2))"),
])

# ---------------- 05: intent-plane alignment in a whitened latent
save("05_wilson_latent_alignment.ipynb", [
 md("# Step 5: label-free alignment of the intent plane inside a whitened latent (authors' pairs)",
    "Step 2 showed that drift is close to orthogonal in each session's own whitened principal-component latent for k >= 4 (92% of the within-session ceiling, with labels). This step applies the designed-statistics idea there without labels on the later session: estimate the intent plane (a k x 2 orthonormal frame) of the later session by maximizing the likelihood of its latent projected on that plane under the reference session's intent-plane density, then decode with the reference readout. It reports the plane recovery (principal-angle cosines against the label-fitted oracle plane), the same plane with its in-plane orientation fitted on labels (separates plane recovery from orientation recovery), a shared-latent continuity variant, and the oracle orthogonal map in each latent, next to no / mean recalibration and the released HMM, Stabilizer, HMM-Stabilizer and ADAN scores on the same pairs (pairs at most 90 days apart plus the 2021 project pairs, as in notebook 04).",
    "Prerequisites: updated `bci_symbreak.zip`, T5 data and `wilson_code` under `BCI/data/`, and `results/wilson_baseline/headtohead_r2_pairs.csv` from notebook 04 (supplies the baselines for the same pairs).",
    "Smoke test first (`MAXP = 5`), then `MAXP = None` (roughly 30-60 minutes). **Send back** `headtohead_latent_summary.csv`, `headtohead_latent_pairs.csv`."),
 code(*SETUP),
 code("REPO = B + '/data/wilson_code'; ROOT = (glob.glob(B + '/data/**/PRITpaper2025', recursive=True) or [None])[0]; OUT = B + '/results/wilson_baseline'; os.makedirs(OUT, exist_ok=True)",
      "print('repo', os.path.isdir(REPO), '| root', ROOT, '| baselines csv', os.path.exists(OUT + '/headtohead_r2_pairs.csv'))"),
 code("MAXP = 5   # None for the full subset",
      "args = ['colab/run_headtohead.py', REPO, ROOT, OUT, '--script', 'latent', '--max-days', '90', '--include-project', '--tag', '_latent', '--ks', '4', '6'] + (['--max-pairs', str(MAXP)] if MAXP else [])",
      "run(args)",
      "import pandas as pd; s = pd.read_csv(OUT + '/headtohead_latent_summary.csv'); display(s[s.metric.isin(['pearson_r', 'R2_score'])].pivot_table(index=['metric', 'method'], columns='group', values='median_fraction_of_supervised').round(2))"),
])

# ---------------- 06: temporal plane finder
save("06_wilson_temporal_plane.ipynb", [
 md("# Step 6: does a temporal criterion find the intent plane that the density criterion missed?",
    "Step 5 found the intent plane in 0-1% of pairs by maximising the likelihood of the projected latent under the reference intent density. This step adds two label-free finders that also use the lagged autocorrelation of the projected latent (it must match the reference session's intent plane): `temporal` (plane from autocorrelation, orientation from the density) and `combined` (density and autocorrelation together). Same pairs, split, latent and scoring as step 5; the only labels used on the later session are in the rows marked `planeorient` and in the oracle.",
    "Prerequisites: updated `bci_symbreak.zip`, T5 data and `wilson_code` under `BCI/data/`, and `results/wilson_baseline/headtohead_r2_pairs.csv` (baselines for the same pairs).",
    "**What to look at first:** the recovery rate and median principal cosine of `temporal` and `combined` (chance is 0-1% and 0.19-0.25) and `own*_temporal_misfit` against `own*_ref_fingerprint_oracle_misfit` in the pairs csv (the found plane fits the reference fingerprint almost exactly by construction; the true plane's own misfit shows how much the intent dynamics themselves change between sessions).",
    "Smoke test first (`MAXP = 5`), then `MAXP = None` (roughly 1-2 hours). **Send back** `headtohead_temporal_summary.csv` and `headtohead_temporal_pairs.csv`."),
 code(*SETUP),
 code("REPO = B + '/data/wilson_code'; ROOT = (glob.glob(B + '/data/**/PRITpaper2025', recursive=True) or [None])[0]; OUT = B + '/results/wilson_baseline'; os.makedirs(OUT, exist_ok=True)",
      "print('repo', os.path.isdir(REPO), '| root', ROOT, '| baselines csv', os.path.exists(OUT + '/headtohead_r2_pairs.csv'))"),
 code("MAXP = 5   # None for the full subset",
      "args = ['colab/run_headtohead.py', REPO, ROOT, OUT, '--script', 'latent', '--temporal', '--max-days', '90', '--include-project', '--tag', '_temporal', '--ks', '4', '6'] + (['--max-pairs', str(MAXP)] if MAXP else [])",
      "run(args)",
      "import pandas as pd; s = pd.read_csv(OUT + '/headtohead_temporal_summary.csv'); display(s[s.metric.isin(['pearson_r'])].pivot_table(index='method', columns='group', values='median_fraction_of_supervised').round(2)); display(s[s.metric.isin(['recovery', 'planecos'])][['group', 'method', 'median_fraction_of_supervised']])"),
])

# ---------------- 07: orientation diagnostic
save("07_wilson_orientation.ipynb", [
 md("# Step 7: is the in-plane orientation identifiable even when the plane is known?",
    "Steps 5-6 estimated the intent plane without labels and then its orientation inside the plane from the density; the label-free decoders scored about 0. This step separates the two: the plane is the later session's label-fitted plane (labels used for the plane only) and the orientation inside it is chosen by the reference density alone. If the score is still about 0, the orientation is not identifiable from the latent (radial-8 symmetry), whatever plane finder is used.",
    "Fast (seconds per pair). Prerequisites as in step 5. **Send back** `headtohead_orient_summary.csv` and `headtohead_orient_pairs.csv`."),
 code(*SETUP),
 code("REPO = B + '/data/wilson_code'; ROOT = (glob.glob(B + '/data/**/PRITpaper2025', recursive=True) or [None])[0]; OUT = B + '/results/wilson_baseline'; os.makedirs(OUT, exist_ok=True)",
      "print('repo', os.path.isdir(REPO), '| root', ROOT, '| baselines csv', os.path.exists(OUT + '/headtohead_r2_pairs.csv'))"),
 code("MAXP = 5   # None for the full subset",
      "args = ['colab/run_headtohead.py', REPO, ROOT, OUT, '--script', 'latent', '--orient-only', '--max-days', '90', '--include-project', '--tag', '_orient', '--ks', '4', '6'] + (['--max-pairs', str(MAXP)] if MAXP else [])",
      "run(args)",
      "import pandas as pd; s = pd.read_csv(OUT + '/headtohead_orient_summary.csv'); display(s[s.metric.isin(['pearson_r'])].pivot_table(index='method', columns='group', values='median_fraction_of_supervised').round(2)); display(s[s.metric.isin(['orientation'])][['group', 'method', 'median_fraction_of_supervised']])"),
])

# ---------------- 08: designed target layouts
save("08_wilson_designed_layout.ipynb", [
 md("# Step 8: does the orientation become identifiable under a designed (asymmetric) target layout?",
    "Step 7 showed that on the sessions' natural, nearly symmetric direction distribution the orientation inside the true plane is not identifiable (reflections in about half of the pairs). The paper's theory says this is what symmetry does, and that an asymmetric design removes it. Here each session's bins are resampled by cursor-to-target direction, as in the paper's semi-real test: `irregular5` keeps the five directions {0,1,2,5,7} x 45 degrees equally often (no rotational or reflection symmetry), `uniform8` keeps all eight equally often (the symmetric control). Same pairs, split, latent and scoring as steps 5 and 7; mean and supervised recalibration are recomputed on the resampled data, so the published methods (which are not available for resampled bins) are not in these tables.",
    "**Part A** (fast): orientation given the label-fitted plane, `irregular5` against `uniform8`. **Part B** (30-60 min): the full label-free density plane search under `irregular5`. Temporal order is destroyed by the resampling, so the temporal finders cannot be run here. Smoke test first (`MAXP = 5`), then `MAXP = None`.",
    "**Send back** the `headtohead_orient_irreg5_*`, `headtohead_orient_unif8_*` and `headtohead_latent_irreg5_*` summary and pairs csv files."),
 code(*SETUP),
 code("REPO = B + '/data/wilson_code'; ROOT = (glob.glob(B + '/data/**/PRITpaper2025', recursive=True) or [None])[0]; OUT = B + '/results/wilson_baseline'; os.makedirs(OUT, exist_ok=True)",
      "print('repo', os.path.isdir(REPO), '| root', ROOT)"),
 code("MAXP = 5   # None for the full subset",
      "base = ['colab/run_headtohead.py', REPO, ROOT, OUT, '--script', 'latent', '--max-days', '90', '--include-project', '--ks', '4', '6'] + (['--max-pairs', str(MAXP)] if MAXP else [])",
      "run(base + ['--orient-only', '--design', 'irregular5', '--tag', '_orient_irreg5'])",
      "run(base + ['--orient-only', '--design', 'uniform8', '--tag', '_orient_unif8'])",
      "import pandas as pd",
      "for t in ('_orient_irreg5', '_orient_unif8'):",
      "    s = pd.read_csv(OUT + f'/headtohead{t}_summary.csv'); print(t); display(s[s.metric.isin(['orientation'])][['group', 'method', 'median_fraction_of_supervised']]); display(s[s.metric == 'pearson_r'].pivot_table(index='method', columns='group', values='median_fraction_of_supervised').round(2))"),
 code("# Part B: full label-free density plane search under the irregular design (30-60 min on the full subset)",
      "run(base + ['--design', 'irregular5', '--tag', '_latent_irreg5'])",
      "s = pd.read_csv(OUT + '/headtohead_latent_irreg5_summary.csv'); display(s[s.metric == 'pearson_r'].pivot_table(index='method', columns='group', values='median_fraction_of_supervised').round(2)); display(s[s.metric.isin(['recovery', 'planecos'])][['group', 'method', 'median_fraction_of_supervised']])"),
])

# ---------------- 09: designed layout with temporal order kept
save("09_wilson_designed_layout_trials.ipynb", [
 md("# Step 9: do the density and temporal criteria find the plane together under a designed layout?",
    "Step 8 resampled single bins to the irregular five-direction layout; the density criterion then found the intent plane in 30% (k=4) and 18% (k=6) of pairs, and the orientation was identified once the plane was known, but resampling bins destroys temporal order, so the temporal criterion (step 6) could not be combined with it. Here whole **trials** are resampled (with replacement) so that the cursor-to-target direction at the start of a trial takes only the listed directions, equally often; the bins inside each trial keep their order and the lagged autocorrelation is intact. The temporal and combined finders (density + autocorrelation) are then run exactly as in step 6. Mean and supervised recalibration are recomputed on the resampled data.",
    "**Part A** (the experiment; about 1-1.5 h for the full subset): temporal and combined finders under `irregular5`, density finder skipped. **Part B** (control, optional, about the same time): the same under the symmetric `uniform8` layout, where the orientation should stay unidentifiable. **Part C** (optional, about 1 h): the density finder under the trial-level `irregular5` layout, for a like-for-like comparison. Smoke test first (`MAXP = 5`), then `MAXP = None`.",
    "**Send back** `headtohead_trials_irreg5_*` (and, if run, `headtohead_trials_unif8_*`, `headtohead_trials_irreg5_density_*`) summary and pairs csv files."),
 code(*SETUP),
 code("REPO = B + '/data/wilson_code'; ROOT = (glob.glob(B + '/data/**/PRITpaper2025', recursive=True) or [None])[0]; OUT = B + '/results/wilson_baseline'; os.makedirs(OUT, exist_ok=True)",
      "print('repo', os.path.isdir(REPO), '| root', ROOT)"),
 code("MAXP = 5   # None for the full subset",
      "base = ['colab/run_headtohead.py', REPO, ROOT, OUT, '--script', 'latent', '--max-days', '90', '--include-project', '--ks', '4', '6', '--trial-level'] + (['--max-pairs', str(MAXP)] if MAXP else [])",
      "run(base + ['--temporal', '--no-density', '--design', 'irregular5', '--tag', '_trials_irreg5'])",
      "import pandas as pd",
      "def show(t):",
      "    s = pd.read_csv(OUT + f'/headtohead{t}_summary.csv'); display(s[s.metric == 'pearson_r'].pivot_table(index='method', columns='group', values='median_fraction_of_supervised').round(2)); display(s[s.metric.isin(['recovery', 'planecos'])][['group', 'method', 'median_fraction_of_supervised']])",
      "show('_trials_irreg5')"),
 code("# Part B (control, optional): symmetric eight-direction layout, same procedure",
      "RUN_CONTROL = False",
      "if RUN_CONTROL:",
      "    run(base + ['--temporal', '--no-density', '--design', 'uniform8', '--tag', '_trials_unif8']); show('_trials_unif8')"),
 code("# Part C (optional): the density finder under the trial-level irregular layout",
      "RUN_DENSITY = False",
      "if RUN_DENSITY:",
      "    run(base + ['--design', 'irregular5', '--tag', '_trials_irreg5_density']); show('_trials_irreg5_density')"),
])

# ---------------- 09bc: controls of step 9 (parts B and C only)
save("09bc_wilson_controls.ipynb", [
 md("# Step 9, parts B and C: symmetric control and density finder at the trial level",
    "Part A of step 9 (temporal and combined finders, whole trials resampled to `irregular5`) found the plane in 12-17% of pairs (k=4) and decoded 0.19-0.40 of supervised, below mean recalibration (0.64), with ~10 trials per direction. Two controls settle the attribution:",
    "**Part B** (`uniform8`, symmetric): same procedure under the symmetric eight-direction layout. If the finders do as well here as under `irregular5`, the criterion is not using the designed asymmetry. **Part C** (density finder, `irregular5`, trial level): the density finder alone on exactly the layout of part A. If it does about as well as the combination, the temporal criterion adds nothing here; if much better, the combination is hurting.",
    "Each part takes about an hour on the full subset. Smoke test first (`MAXP = 5`, a few minutes), then `MAXP = None`. Pairs are skipped when a direction has fewer than 5 trials; `uniform8` needs trials in all eight directions, so expect fewer pairs than in part A (the log prints how many were evaluated).",
    "**Send back** `headtohead_trials_unif8_*` and `headtohead_trials_irreg5_density_*` summary and pairs csv files (in `BCI/results/wilson_baseline/`)."),
 code(*SETUP),
 code("REPO = B + '/data/wilson_code'; ROOT = (glob.glob(B + '/data/**/PRITpaper2025', recursive=True) or [None])[0]; OUT = B + '/results/wilson_baseline'; os.makedirs(OUT, exist_ok=True)",
      "print('repo', os.path.isdir(REPO), '| root', ROOT)",
      "MAXP = 5   # smoke test; None for the full subset",
      "base = ['colab/run_headtohead.py', REPO, ROOT, OUT, '--script', 'latent', '--max-days', '90', '--include-project', '--ks', '4', '6', '--trial-level'] + (['--max-pairs', str(MAXP)] if MAXP else [])",
      "import pandas as pd",
      "def show(t):",
      "    s = pd.read_csv(OUT + f'/headtohead{t}_summary.csv'); display(s[s.metric == 'pearson_r'].pivot_table(index='method', columns='group', values='median_fraction_of_supervised').round(2)); display(s[s.metric.isin(['recovery', 'planecos', 'orientation'])][['group', 'method', 'median_fraction_of_supervised']])"),
 md("## Part B: symmetric uniform8 control"),
 code("run(base + ['--temporal', '--no-density', '--design', 'uniform8', '--tag', '_trials_unif8']); show('_trials_unif8')"),
 md("## Part C: density finder, irregular5, trial level"),
 code("run(base + ['--design', 'irregular5', '--tag', '_trials_irreg5_density']); show('_trials_irreg5_density')"),
 md("## Reading the result",
    "Compare with part A (`headtohead_trials_irreg5_summary.csv`): plane recovery and decoding as fractions of supervised recalibration, per method. Part B high recovery with little decoding means the temporal criterion finds a plane but cannot orient it; part C at least as good as the combined finder means the temporal term adds nothing at this sample size."),
])

# ---------------- 10: Sabes designed-layout emulation
save("10_sabes_designed_layout.ipynb", [
 md("# Step 10: designed layouts on the Sabes reaching sessions (about 3x more reaches per direction than T5)",
    "Step 9 was confounded by ~10 trials per direction. The Sabes lab recordings (Zenodo 583331, CC BY 4.0; monkey Indy: 37 sessions over ~10 months, ~20,000 reaches; monkey Loco: 10 sessions over ~1 month) give ~500 self-paced reaches per session, so whole reaches can be resampled to a designed layout with roughly 30 distinct reaches per direction per half-session (about 3x the T5 sessions; the output reports the actual count), dynamics intact inside every reach. That is a moderate, not a decisive, increase in samples. The layout is still **emulated by resampling**, not imposed during recording.",
    "Layouts: `natural` (grid targets, symmetric by construction), `uniform8` (symmetric control), `irregular5` (no symmetry). Finders: temporal and combined (default), density (`RUN_DENSITY`), orientation diagnostic (`--orient`). Scores are fractions of supervised recalibration, as in steps 6-9.",
    "**Run order:** 1 download (a few GB; local Colab disk, resumable) and inspect the file layout; 2 symmetry check of the reach directions; 3 smoke test (`--max-pairs 3`; prints timing); 4 the run. The loader follows the dataset's documented HDF5 layout but has only been tested on synthetic files in that layout, so check cell 3's output (channels, areas, number of target changes) before the long run.",
    "**Send back:** the output of the inspect cell, `symmetry_summary.csv`, `sabes_summary.csv` and `sabes_pairs.csv` (in `BCI/results/sabes/`)."),
 code(*SETUP),
 code("subprocess.call([sys.executable, '-m', 'pip', 'install', '-q', 'requests', 'pandas', 'scikit-learn'])",
      "DATA = '/content/sabes'; OUT = B + '/results/sabes'; os.makedirs(DATA, exist_ok=True); os.makedirs(OUT, exist_ok=True)",
      "NFILES = 12   # first 12 Indy sessions (consecutive in time, many pairs within 90 days); None for all of Indy",
      "run(['experiments/sabes_data.py', 'download', '--out', DATA, '--monkey', 'indy'] + (['--max-files', str(NFILES)] if NFILES else []))"),
 md("## Check the file layout (read this output before the long run)"),
 code("first = sorted(glob.glob(DATA + '/*.mat'))[0]; print(first)",
      "run(['experiments/sabes_data.py', 'inspect', first])"),
 md("## Symmetry of the natural reach directions",
    "Tests, per session, whether the distribution of reach start directions is invariant under the half-turn, quarter-turn and the four axis/diagonal reflections. Consistent with symmetry means the natural layout cannot identify the orientation."),
 code("run(['experiments/symmetry_check.py', '--sabes-dir', DATA, '--monkey', 'indy', '--out', OUT])"),
 md("## Smoke test (a few pairs)"),
 code("run(['experiments/sabes_designed_layout.py', '--data-dir', DATA, '--out', OUT, '--monkey', 'indy', '--max-files', str(NFILES) if NFILES else '12', '--max-pairs', '3', '--orient', '--tag', '_smoke'])"),
 md("## The run",
    "`PAIR_STRIDE = 2` evaluates every second pair (halves the time); use 1 for all pairs. `RUN_DENSITY = True` adds the density finder (slower)."),
 code("PAIR_STRIDE = 1; RUN_DENSITY = False",
      "args = ['experiments/sabes_designed_layout.py', '--data-dir', DATA, '--out', OUT, '--monkey', 'indy', '--max-days', '90', '--ks', '4', '6', '--pair-stride', str(PAIR_STRIDE), '--orient'] + (['--max-files', str(NFILES)] if NFILES else []) + (['--density'] if RUN_DENSITY else [])",
      "run(args)",
      "import pandas as pd",
      "s = pd.read_csv(OUT + '/sabes_summary.csv'); display(s[(s.metric == 'pearson_r') & (s.group == 'all pairs')].pivot_table(index='method', columns='design', values='median_fraction_of_supervised').round(2))"),
])

# ---------------- 11: symmetry of the T5 sessions
save("11_wilson_symmetry.ipynb", [
 md("# Step 11: how symmetric are the T5 trial directions?",
    "Measures, for every T5 session (authors' loading), whether the distribution of trial start directions is invariant under the half-turn, quarter-turn and the four axis/diagonal reflections (parametric bootstrap, n trials per session reported). Needs the Python 3.9 environment of notebook 01 (built here if absent), a few minutes.",
    "**Send back** `symmetry_summary_t5.csv` and `symmetry_sessions_t5.csv` (in `BCI/results/wilson_baseline/`)."),
 code(*SETUP),
 code("REPO = B + '/data/wilson_code'; ROOT = (glob.glob(B + '/data/**/PRITpaper2025', recursive=True) or [None])[0]; OUT = B + '/results/wilson_baseline'; os.makedirs(OUT, exist_ok=True)",
      "print('repo', os.path.isdir(REPO), '| root', ROOT)",
      "run(['colab/run_headtohead.py', REPO, ROOT, OUT, '--script', 'symmetry', '--tag', '_t5'])",
      "import pandas as pd",
      "display(pd.read_csv(OUT + '/symmetry_summary_t5.csv'))"),
])

# ---------------- 02: orthogonality diagnostic
save("02_orthogonality_diagnostic.ipynb", [
 md("# Step 2: in which latent space is drift close to orthogonal?",
    "For each T5 radial-8 session pair, this fits maps from the later session's latent to the reference latent on training trials (condition-averaged direction x phase means) and scores the reference decoder on held-out trials after (i) no map, (ii) the best orthogonal map, (iii) the best general linear map. A within-session decoder gives the ceiling. Labels are used only for diagnosis.",
    "**Decision rule.** If R2(orthogonal) is close to R2(general linear) and well above R2(no map) for some latent type and dimension k, an orthogonal-drift model is plausible in that space and label-free alignment is worth attempting there. If R2(linear) is clearly above R2(orthogonal), drift needs a general-linear model; if both are near the no-map level, that latent does not carry stable intent information.",
    "**Send back:** `BCI/results/t5_orthogonality/t5_orthogonality_summary.csv` and `t5_orthogonality.png`."),
 code(*SETUP),
 code("OUT = B + '/results/t5_orthogonality'",
      "run(['experiments/t5_orthogonality_diagnostic.py', '--data-dir', B + '/data', '--out', OUT, '--ks', '2', '4', '6', '8'])",
      "import pandas as pd",
      "from IPython.display import Image, display",
      "display(pd.read_csv(OUT + '/t5_orthogonality_summary.csv')); display(Image(OUT + '/t5_orthogonality.png'))"),
])

print("notebooks written:", sorted(f for f in os.listdir(HERE) if f.endswith('.ipynb')))
