# Notebooks

All notebooks start from `bci_symbreak.zip` in `Research/Physics/BCI/` on Drive and unpack the code themselves; none depends on another notebook. Run them in a fresh runtime.

| Notebook | Purpose | Time | What to send back |
| --- | --- | --- | --- |
| `BCI_independent.ipynb` | NoMAD real-data test (cell A), save code (cell B) | minutes | `results/real_nomad/real_nomad_summary.csv` |
| `01_wilson_baseline.ipynb` | Part A: read the authors' repository and precomputed results (reconnaissance). Part B: run their Figure 1 and Figure 3 notebooks on your data | A: 1 min; B: long | `results/wilson_baseline/wilson_recon.txt` |
| `02_orthogonality_diagnostic.ipynb` | Find the latent space and dimension in which T5 drift is close to an orthogonal map | minutes | `results/t5_orthogonality/t5_orthogonality_summary.csv` and `.png` |
| `05_wilson_latent_alignment.ipynb` | Label-free intent-plane search in a whitened latent (density criterion), authors' pairs | 30-60 min | `headtohead_latent_summary.csv`, `headtohead_latent_pairs.csv` |
| `06_wilson_temporal_plane.ipynb` | Same, with the temporal (lagged autocorrelation) and combined finders | 1-2 h | `headtohead_temporal_summary.csv`, `headtohead_temporal_pairs.csv` |
| `07_wilson_orientation.ipynb` | Orientation diagnostic: plane from labels, orientation from the density | minutes | `headtohead_orient_summary.csv`, `headtohead_orient_pairs.csv` |
| `08_wilson_designed_layout.ipynb` | Orientation and density plane search on sessions resampled to an irregular five-direction design (and an eight-direction control) | A: minutes; B: 30-60 min | `headtohead_orient_irreg5_*`, `headtohead_orient_unif8_*`, `headtohead_latent_irreg5_*` csv |
| `09_wilson_designed_layout_trials.ipynb` | Whole trials resampled to the irregular layout (temporal order kept): temporal and combined plane finders; optional symmetric control and density finder | A: 1-1.5 h | `headtohead_trials_irreg5_*` csv |
| `09bc_wilson_controls.ipynb` | Step 9 parts B and C: symmetric `uniform8` control and the density finder at trial level, same pairs as part A | smoke: minutes; each part ~1 h | `headtohead_trials_unif8_*`, `headtohead_trials_irreg5_density_*` csv |
| `10_sabes_designed_layout.ipynb` | Sabes reaching sessions (Zenodo 583331): symmetry of natural reach directions, then whole reaches resampled to `natural` / `uniform8` / `irregular5`; temporal, combined (and optionally density) finders, orientation diagnostic | download a few GB; run tens of minutes to ~2 h | `symmetry_summary.csv`, `sabes_summary.csv`, `sabes_pairs.csv` |
| `11_wilson_symmetry.ipynb` | Direction-symmetry test of every T5 session (half-turn, quarter-turn, axis and diagonal reflections) | minutes | `symmetry_summary_t5.csv`, `symmetry_sessions_t5.csv` |

`make_notebooks.py` regenerates 01, 02 and 04-11 (and 09bc). The scripts they call live in `colab/` and `experiments/`, so everything is reproducible from the zip.
