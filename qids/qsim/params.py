"""Misura dei parametri del dataset che governano i runtime quantistici
(Step 2 del framework, Tabella 2 del paper).

* mu(X) (Definizione B.3): min su p in [0,1] di sqrt(s_2p(X) * s_2(1-p)(X^T)),
  confrontato con la norma di Frobenius. s_q(X) = max_i ||X_i,.||_q^q.
* norma spettrale ||X||, norma di Frobenius ||X||_F, sigma_min effettivo,
  numero di condizionamento effettivo, theta e k per un target di varianza p.
"""

import numpy as np

__all__ = ["s_q", "mu", "best_mu", "spectral_norm", "frobenius_norm",
           "dataset_parameters"]


def s_q(X, q: float) -> float:
    """s_q(X) = max_i ||X_i,.||_q^q (massima q-norma^q di riga).
    Per q=0 conta i nonzeri per riga (sparsita' massima)."""
    X = np.asarray(X)
    if q == 0:
        return float(np.max(np.count_nonzero(X, axis=1)))
    return float(np.max(np.sum(np.abs(X) ** q, axis=1)))


def mu(X, p: float) -> float:
    """mu_p(X) = sqrt(s_2p(X) * s_2(1-p)(X^T)) (Definizione B.3)."""
    return float(np.sqrt(s_q(X, 2.0 * p) * s_q(np.asarray(X).T, 2.0 * (1.0 - p))))


def frobenius_norm(X) -> float:
    return float(np.linalg.norm(np.asarray(X), "fro"))


def spectral_norm(X) -> float:
    """||X|| = sigma_max, via matrice di Gram (economico per d piccolo)."""
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    G = X.T @ X if n >= d else X @ X.T
    return float(np.sqrt(max(np.linalg.eigvalsh(G).max(), 0.0)))


def best_mu(X, grid=None):
    """Cerca il mu(X) minimo su una griglia di p e lo confronta con ||X||_F.

    Restituisce (mu_min, descrizione), es. (431.2, 'p=0.85') o
    (431.2, 'Frobenius').
    """
    if grid is None:
        grid = np.arange(0.0, 1.0001, 0.05)
    vals = {f"p={p:.2f}": mu(X, p) for p in grid}
    fro = frobenius_norm(X)
    vals["Frobenius"] = fro
    best_key = min(vals, key=vals.get)
    return vals[best_key], best_key, vals


def dataset_parameters(X, p_target: float | None = None) -> dict:
    """Misura tutti i parametri di Tabella 2 su una matrice standardizzata X.

    Se p_target e' dato calcola anche k, theta e sqrt(p) per quel livello di
    varianza spiegata.
    """
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    G = X.T @ X
    evals = np.clip(np.linalg.eigvalsh(G)[::-1], 0.0, None)
    sigma = np.sqrt(evals)
    nonzero = sigma > 1e-10 * sigma.max()
    sigma_nz = sigma[nonzero]
    mu_val, mu_kind, mu_all = best_mu(X)
    out = {
        "n": int(n),
        "d": int(d),
        "spectral_norm": float(sigma.max()),
        "frobenius_norm": frobenius_norm(X),
        "sigma_min": float(sigma_nz.min()),
        "condition_number_eff": float(sigma.max() / sigma_nz.min()),
        "rank_eff": int(nonzero.sum()),
        "mu": float(mu_val),
        "mu_choice": mu_kind,
    }
    if p_target is not None:
        ratios = np.cumsum(evals) / evals.sum()
        k = int(np.searchsorted(ratios, p_target) + 1)
        out.update({
            "p_target": float(p_target),
            "k": k,
            "p_reached": float(ratios[k - 1]),
            "theta": float((sigma[k - 1] + (sigma[k] if k < len(sigma) else 0)) / 2),
            "sqrt_p": float(np.sqrt(ratios[k - 1])),
        })
    return out
