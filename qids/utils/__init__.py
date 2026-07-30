"""Utility condivise: config, I/O risultati, seeding, generazione tabelle."""

from .config import EXPERIMENTS, GLOBAL_SEED, RESULTS_DIR, FIGURES_DIR
from .io import save_table, save_json, ensure_dir, to_latex
from .seeding import make_rng
