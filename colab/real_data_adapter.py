"""PLACEHOLDER for the real-data adapter (not implemented: the exact file layout of the downloaded datasets is unknown until
manifest.json exists). Run colab/inspect_data.py first, then implement load_sessions(...) to return, per session:
  X      : (n_bins, n_channels) neural features
  Z      : (n_bins, 2) cursor velocity / intent (for the reference configuration only)
  config : 'radial8' | 'grid' | 'random'  (task configuration label)
and then use experiments/real_data_protocol.py (ambiguity_index, estimate_Q_2d) to test the paper's Section 6 prediction."""
def load_sessions(data_dir):
    raise NotImplementedError("Run colab/inspect_data.py, share results/.../manifest.json, then implement this adapter.")
