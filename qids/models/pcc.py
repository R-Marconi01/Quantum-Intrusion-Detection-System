"""Principal Component Classifier (Shyu et al., 2003) -- Figura 2a del paper.

Statistiche:
    T1 = sum_{i in top-k}   y_i^2 / lambda_i        (componenti maggiori)
    T2 = sum_{i in least-q} y_i^2 / lambda_i        (componenti minori)
con y_i = e_i^T z su osservazioni standardizzate z.

Un campione e' un attacco se T1 > c1 (major-only) oppure T1 > c1 OR T2 > c2
(major+minor). Le soglie c1, c2 sono i quantili empirici delle statistiche
su dati normali, calibrati sul false alarm rate alpha: per major-only
c1 = quantile(T1; 1-alpha); per major+minor si usa 1-alpha/2 su ciascuna
statistica, cosi' che il tasso di falso allarme complessivo sia ~alpha
(convenzione di Shyu et al.).
"""

import numpy as np

__all__ = ["PCC"]


def _t_statistic(Z, components, eigenvalues):
    """T(z) = sum_i (e_i^T z)^2 / lambda_i, vettorizzata su Z (n, d).

    Gli autovalori vicini a zero (componenti sotto il rank numerico, o
    arrotondati a 0 dalla phase estimation) sono floorati al piu' piccolo
    autovalore positivo per evitare divisioni per zero, mantenendo il loro
    forte peso nella statistica (regolarizzazione di Tikhonov implicita)."""
    Y = np.asarray(Z, dtype=float) @ components.T          # (n, k)
    lam = np.asarray(eigenvalues, dtype=float).copy()
    positive = lam[lam > 0]
    floor = positive.min() if positive.size else 1.0
    lam[lam <= 0] = floor
    return np.sum(Y**2 / lam[None, :], axis=1)


class PCC:
    """PCC di Shyu et al. su un modello PCA (classico o QPCA).

    Parameters
    ----------
    components, eigenvalues : modello maggiore (k componenti).
    minor_components, minor_eigenvalues : modello minore (q componenti),
        opzionali; se presenti si usa la regola T1 > c1 OR T2 > c2.
    """

    def __init__(self, components, eigenvalues,
                 minor_components=None, minor_eigenvalues=None):
        self.components = np.atleast_2d(np.asarray(components, dtype=float))
        self.eigenvalues = np.asarray(eigenvalues, dtype=float)
        self.minor_components = (np.atleast_2d(np.asarray(minor_components, dtype=float))
                                 if minor_components is not None else None)
        self.minor_eigenvalues = (np.asarray(minor_eigenvalues, dtype=float)
                                  if minor_eigenvalues is not None else None)
        self.use_minor = self.minor_components is not None

    def scores(self, Z):
        """Restituisce T1 (e T2 se il modello minore e' presente)."""
        t1 = _t_statistic(Z, self.components, self.eigenvalues)
        if not self.use_minor:
            return t1, None
        t2 = _t_statistic(Z, self.minor_components, self.minor_eigenvalues)
        return t1, t2

    def calibrate(self, Z_normal, alpha: float):
        """Calcola le soglie c1 (e c2) come quantili empirici su dati normali."""
        t1, t2 = self.scores(Z_normal)
        if self.use_minor:
            self.c1_ = float(np.quantile(t1, 1.0 - alpha / 2.0))
            self.c2_ = float(np.quantile(t2, 1.0 - alpha / 2.0))
        else:
            self.c1_ = float(np.quantile(t1, 1.0 - alpha))
            self.c2_ = None
        self.alpha_ = alpha
        return self

    def predict(self, Z):
        """1 = attacco, 0 = normale."""
        t1, t2 = self.scores(Z)
        pred = t1 > self.c1_
        if self.use_minor:
            pred = pred | (t2 > self.c2_)
        return pred.astype(int)
