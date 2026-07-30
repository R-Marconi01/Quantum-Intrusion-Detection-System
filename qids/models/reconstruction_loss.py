"""Anomaly detection con reconstruction loss (Verkerken et al.) -- Figura 2c.

Il campione z e' proiettato sulle top-k componenti e riproiettato nello
spazio originale: y = E_k E_k^T z. L'anomaly score e' la SSE
score(z) = sum_j (z_j - y_j)^2; se score > t il campione e' un attacco.

La soglia t puo' essere fissata (valori del paper: 0.425 su CIC-IDS2017,
0.443 su DARKNET) oppure ottimizzata sul validation set massimizzando l'F1.
"""

import numpy as np

from .metrics import binary_metrics

__all__ = ["ReconstructionLossDetector"]


class ReconstructionLossDetector:

    def __init__(self, components, threshold: float | None = None):
        self.components = np.atleast_2d(np.asarray(components, dtype=float))
        self.threshold = threshold

    def scores(self, Z):
        Z = np.asarray(Z, dtype=float)
        Y = Z @ self.components.T
        R = Z - Y @ self.components
        return np.einsum("ij,ij->i", R, R)

    def tune_threshold(self, Z_val, y_val, grid_size: int = 400):
        """Sceglie t massimizzando l'F1 sul validation set."""
        s = self.scores(Z_val)
        candidates = np.quantile(s, np.linspace(0.01, 0.999, grid_size))
        best_f1, best_t = -1.0, None
        for t in np.unique(candidates):
            f1 = binary_metrics(y_val, s > t)["f1"]
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        self.threshold = best_t
        return best_t, best_f1

    def predict(self, Z):
        if self.threshold is None:
            raise RuntimeError("Soglia non impostata: passare threshold o chiamare tune_threshold")
        return (self.scores(Z) > self.threshold).astype(int)
