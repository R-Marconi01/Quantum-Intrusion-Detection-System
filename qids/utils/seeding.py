"""Gestione riproducibile dei generatori casuali."""

import numpy as np

from .config import GLOBAL_SEED

__all__ = ["make_rng"]


def make_rng(experiment: str = "", run: int = 0, base_seed: int = GLOBAL_SEED):
    """Restituisce un np.random.Generator deterministico per (esperimento, run).

    Usare un seed derivato dal nome dell'esperimento e dall'indice del run
    permette di ripetere ogni esperimento con seed diversi (per media +-
    deviazione standard) mantenendo la piena riproducibilita'.
    """
    seed = np.random.SeedSequence([base_seed, abs(hash(experiment)) % (2**32), run])
    return np.random.default_rng(seed)
