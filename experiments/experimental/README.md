# Experimental: higher-dimensional (k-D) label-free decoder adaptation on T5

`real_t5_manifold.py` adapts a k x 2 readout in a k-D PCA latent (shared channel space) by EM / self-training against the known design mixture, starting either from the reference decoder
("continuity") or from random starts ("free"). Scoring uses intent labels only for R2.

## Status: did NOT pass its simulated sanity check
On simulated T5-format sessions (`--synthetic`, small drift of 0.05-0.12 rad per session, reference-decoder R2 0.74, supervised refit 0.76) the adapted readout scored R2 0.30-0.48 (continuity start)
and about -0.8 to -1.4 (random starts), i.e. WORSE than the unchanged reference decoder. A direct check showed the EM iteration degrades output-angle agreement monotonically with the number of iterations
even when started from the supervised solution (agreement 0.92 -> 0.56 after 30 iterations at ridge 50; 0.70 at ridge 5000), so the failure is in the self-training step (it sharpens clusters in output space
regardless of the true labels), not in the scoring. An earlier likelihood-maximisation variant and a sliced-Wasserstein O(k) alignment variant failed similarly in simulation.
It was therefore NOT run on real data and is left out of the notebook. Fixing it needs a different adaptation objective (e.g. constrained to a low-dimensional correction of the reference decoder).
