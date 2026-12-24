# bci_symbreak — code to reproduce the results

Repository: https://github.com/SyedUmerHannan/bcisym

Code and raw results for *Designing intent statistics for label-free rotation recovery* (Syed Umer Hannan). This repository contains what is needed to rerun the analyses; the manuscript is not included.

The question: after a recording shift, a BCI decoder must recover an unknown orthogonal map between neural latents and intended movement. In a linear-Gaussian model the map is identifiable only up to the stabilizer of the intent distribution, so a task layout with no symmetry is needed to pin it down without labels. The code covers the theory's numerical checks, simulations of layouts and failure modes, and real-data tests on three public data sets (T5 human sessions, NoMAD monkey center-out sessions, Sabes monkey cursor sessions).

## Setup

```
pip install -r requirements.txt      # simulations; real-data scripts: requirements-realdata.txt
python tests/test_theorem.py         # theorem checks; also test_composite.py and test_noise_dpi.py
```

Audit a 2-D design (information needed to break the symmetry, sample-size bounds):

```
PYTHONPATH=src python -m bcisym.audit --angles-deg 0 45 90 135 180 225 270 315 --weights 1.2 0.8 1.1 0.9 1.05 0.95 1.15 0.85
```

## Simulations (no data needed, single core)

Run from the repository root; each script writes its CSV and log to `results/`.

| Script | Output | Content |
| --- | --- | --- |
| `experiments/e1_tradeoff.py` | `e1_tradeoff.csv`, `e1_random_designs.csv` | entropy cost against symmetry-breaking information |
| `e2_layouts.py` | `e2_layouts.csv`, `e2_contam.csv` | regular and irregular 2-D layouts |
| `e3_sessions.py`, `e4_3d.py` | `e3_sessions.csv`, `e4_3d.csv` | day-to-day pipeline; 3-D layouts |
| `e5_mismatch.py`, `e5b`, `e5c`, `e5d`, `e5e` | `e5*.csv` | model mismatch, whitening, affine refinement, frequency change |
| `e6_theoremB.py` | `e6_theoremB.csv` | two-sided sample complexity |
| `e7_letters.py` | `e7_letters.csv` | radial menu with letter frequencies |
| `e8_optimize.py`, `e8b_validate.py` | `e8_optimize.csv`, `e8b_validate.csv` | optimized visit frequencies |
| `e9_costs.py`, `e10_sweep.py` | `e9_costs.csv`, `e10_sweep.csv` | Bayes target error; fine skew sweep |
| `e11_continuity.py` | `e11_continuity.csv` | continuity-prior baseline |
| `e12_crb.py`, `e13_pricelaw.py` | `e12_crb.csv`, `e13_pricelaw.csv` | local accuracy against the Cramér–Rao bound; price law |
| `e14_composite.py`, `e14b` | `e14*.csv` | two-context designs: reflection cap, recovery, allocation |
| `e15_robust.py`, `e16*.py` | `e15*`, `e16*` | designs under changed visit frequencies |
| `e17_entropy_matched.py` | `e17*` | controls at matched target entropy |
| `make_ext_assets.py` | `results/assets/` | tables and figure of the extension |
| `analyze.py`, `make_tables.py` | `results/tables.md` | summaries and tables from the CSVs |

`colab/run_all.py` runs the core simulations (e1–e8b) and the table builders in sequence. Rerunning `e12_crb.py` here reproduces the shipped `results/e12_crb.csv` exactly. `results/tables.md` has been regenerated with the current code (`make_tables.py`).

## Real-data analyses

No data are included. Download them from the original sources:

| Data | Source |
| --- | --- |
| T5 cursor sessions (Wilson et al. 2025) | Dryad, doi:10.5061/dryad.1jwstqk6g (`colab/get_data.py`); the analyses also use the authors' code, which the notebooks clone |
| NoMAD center-out sessions (Karpowicz et al. 2025) | Dryad, doi:10.5061/dryad.q83bk3jtp (`colab/get_data.py`) |
| Cursor-task monkey sessions (O'Doherty et al. 2017) | Zenodo, doi:10.5281/zenodo.583331 (`python experiments/sabes_data.py download`) |

The analyses were run in Google Colab through the notebooks in `notebooks/`; `notebooks/README.md` lists each notebook's purpose, running time and outputs. The notebooks unpack the code from `bci_symbreak.zip` in `Research/Physics/BCI/` on Google Drive. Real-data scripts also need `requirements-realdata.txt`. Build that file with `python colab/build_notebook_zip.py` (it writes `colab/bci_symbreak.zip`) and upload it to that Drive folder, or change the path in the first notebook cell. They run in a fresh runtime and none depends on another. The head-to-head and latent analyses run inside the authors' own Python environment through `colab/run_headtohead.py`.

| Analysis | Notebook | Main script | Raw outputs |
| --- | --- | --- | --- |
| Published-method baseline, head-to-head, $R^2$ rerun | 01, 04 | `experiments/wilson_headtohead.py` | `results/wilson_baseline/headtohead*` |
| Orthogonality diagnostic | 02 | `experiments/t5_orthogonality_diagnostic.py` | `results/t5_orthogonality/` |
| Label-free plane search (density, temporal, combined) and orientation diagnostic | 05, 06, 07 | `experiments/wilson_latent_alignment.py`, `latent_plane_finders.py` | `results/wilson_baseline/headtohead_{latent,temporal,orient}*` |
| Designed layouts on T5: bins, whole trials, symmetric control, density on trials | 08, 09, 09bc | `experiments/wilson_latent_alignment.py` (`--design`, `--trial-level`) | `results/wilson_baseline/headtohead_{orient,latent}_*`, `headtohead_trials_*` |
| Symmetry of the T5 sessions | 11 | `experiments/wilson_symmetry.py` | `results/wilson_baseline/symmetry_*_t5.csv` |
| Sabes sessions: symmetry and designed layouts | 10 | `experiments/sabes_designed_layout.py`, `symmetry_check.py` | `results/sabes/` |
| NoMAD and T5 end-to-end and semi-real tests | `BCI_independent` (A) | `experiments/real_nomad_test.py`, `real_t5_test.py` | `results/real_nomad/`, `results/real_t5/` |

Self-tests that need no data: `python experiments/symmetry_check.py --selftest` and `python experiments/sabes_designed_layout.py --selftest`; `experiments/sabes_data.py mock` writes synthetic Sabes-format sessions for testing the loader.

## Number checks

`python experiments/verify_paper_numbers.py` recomputes numbers quoted in the paper from the shipped CSVs only; its output at release is in `results/verify_paper_numbers.txt`.
`python experiments/make_ext_assets.py` regenerates the tables and figure of the composite-design and robustness sections. The paper's other figures have no plotting script here; their raw results are in `results/`.

## Notes

- The Sabes analysis uses 12 of the 37 recordings of one monkey. Running notebook 10 on all of them (and on the second monkey) is the natural next check.
- Layouts in the real-data tests are emulated by resampling bins, trials or reaches with labels; they show what an asymmetric task would allow and are not end-to-end tests of a task run with that layout.
- Pairs of sessions reuse sessions, so p-values computed over pairs are optimistic.
- Code is released under the MIT License (`LICENSE`). The raw result files in `results/` are derived from public data sets; please cite the data sets listed above when reusing them.
