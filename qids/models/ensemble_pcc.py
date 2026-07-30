"""Ensemble PCC (estensione proposta dagli autori del paper, Figura 2b).

Tre modi di calcolare y_i a partire dal campione z e dalla componente e_i:
    dot      : y_i = e_i^T z                    (PCC originale)
    cosine   : y_i = e_i^T z / (||e_i|| ||z||)  (similarita' coseno)
    corrcoef : y_i = corrcoef(z, e_i)           (coefficiente di correlazione)

Per ciascun campione si calcola la somma T = sum_i y_i^2 / lambda_i sulle
componenti maggiori (e, se richiesto, anche sulle minori), e ognuna viene
confrontata con la propria soglia. Come nel paper, ogni soglia e' il quantile
1-alpha stimato su dati normali, senza correzione per i confronti multipli;
mettere in OR piu' criteri alza quindi sia la recall sia i falsi positivi
rispetto al PCC, in linea con la Tabella 4. Un campione e' classificato come
attacco se almeno una delle somme supera la propria soglia, il che equivale a
un ensemble di tre (o sei) varianti di PCC.
"""

import numpy as np

__all__ = ["EnsemblePCC"]


def _sums(Z, components, eigenvalues):
    """Restituisce le tre somme (dot, cosine, corrcoef) per ogni riga di Z."""
    Z = np.asarray(Z, dtype=float)
    E = components                                    # (k, d)
    lam = np.asarray(eigenvalues)[None, :]
    Y_dot = Z @ E.T                                   # (n, k)
    z_norm = np.linalg.norm(Z, axis=1, keepdims=True)
    e_norm = np.linalg.norm(E, axis=1)[None, :]
    Y_cos = Y_dot / np.maximum(z_norm * e_norm, 1e-30)
    # corrcoef(z, e) vettorizzato: correlazione tra righe di Z e righe di E
    Zc = Z - Z.mean(axis=1, keepdims=True)
    Ec = E - E.mean(axis=1, keepdims=True)
    num = Zc @ Ec.T
    den = np.linalg.norm(Zc, axis=1, keepdims=True) * np.linalg.norm(Ec, axis=1)[None, :]
    Y_corr = num / np.maximum(den, 1e-30)
    return (np.sum(Y_dot**2 / lam, axis=1),
            np.sum(Y_cos**2 / lam, axis=1),
            np.sum(Y_corr**2 / lam, axis=1))


class EnsemblePCC:
    """Ensemble PCC su modello PCA (classico o QPCA), con o senza minori."""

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
        """Lista delle somme (3 con sole maggiori, 6 con maggiori+minori)."""
        sums = list(_sums(Z, self.components, self.eigenvalues))
        if self.use_minor:
            sums += list(_sums(Z, self.minor_components, self.minor_eigenvalues))
        return sums

    def calibrate(self, Z_normal, alpha: float):
        sums = self.scores(Z_normal)
        self.thresholds_ = [float(np.quantile(s, 1.0 - alpha)) for s in sums]
        self.alpha_ = alpha
        return self

    def predict(self, Z):
        sums = self.scores(Z)
        pred = np.zeros(len(sums[0]), dtype=bool)
        for s, c in zip(sums, self.thresholds_):
            pred |= s > c
        return pred.astype(int)
