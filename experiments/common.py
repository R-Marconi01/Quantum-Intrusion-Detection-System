"""Helper condivisi dagli esperimenti PCC/reconstruction."""

import numpy as np

from qids.qsim import QPCA


def classical_pca_full(X):
    """PCA classica completa. Restituisce (sigma, Vt, eig_cov) dove eig_cov
    sono gli autovalori della covarianza (lambda_i = sigma_i^2 / (n-1))."""
    G = X.T @ X
    evals, evecs = np.linalg.eigh(G)
    order = np.argsort(evals)[::-1]
    evals = np.clip(evals[order], 0, None)
    sigma = np.sqrt(evals)
    Vt = evecs[:, order].T
    return sigma, Vt, evals / (X.shape[0] - 1)


def theta_min_to_sigma_scale(theta_min, n):
    """Converte theta_min dalla scala del paper a quella dei valori singolari.

    Nel paper (Sez. 5.1) theta e theta_min sono soglie su sqrt(lambda_i) dove
    lambda_i e' l'autovalore della *covarianza* (varianza lungo la componente),
    cioe' lambda_i = sigma_i^2 / (n-1). La nostra QPCA lavora sui valori
    singolari grezzi sigma_i, quindi la condizione

        sqrt(lambda_i) < theta_min   <=>   sigma_i < theta_min * sqrt(n-1)

    Senza questa conversione, theta_min = sqrt(0.20) ~ 0.447 verrebbe
    confrontato con sigma_i ~ O(sqrt(n)) e non selezionerebbe alcuna componente
    minore (bug che azzerava il ramo minor di PCC/Ensemble su dati
    standardizzati).
    """
    return None if theta_min is None else float(theta_min) * np.sqrt(n - 1)


def classical_pca_model(X, p, theta_min=None):
    """Modello PCA classico (major, e opzionalmente minor) per un target p.

    Restituisce dict con components/eigenvalues (covarianza) major e minor.
    theta_min e' espresso sulla scala sqrt(varianza) del paper (vedi
    theta_min_to_sigma_scale).
    """
    n = X.shape[0]
    sigma, Vt, eig_cov = classical_pca_full(X)
    ratios = np.cumsum(sigma**2) / np.sum(sigma**2)
    k = int(np.searchsorted(ratios, p) + 1)
    out = {"components": Vt[:k], "eigenvalues": eig_cov[:k], "k": k,
           "sigma": sigma, "Vt": Vt}
    if theta_min is not None:
        theta_sigma = theta_min_to_sigma_scale(theta_min, n)
        nz = sigma > 1e-8 * sigma.max()          # esclude il null-space numerico
        bottom = nz & (sigma < theta_sigma)
        out["minor_components"] = Vt[bottom]
        out["minor_eigenvalues"] = eig_cov[bottom]
        out["q"] = int(bottom.sum())
    return out


def quantum_pca_model(X, cfg, rng, theta_min=None):
    """Modello QPCA (major, e opzionalmente minor) dai parametri d'errore in
    cfg. Converte gli autovalori (sigma^2) in autovalori di covarianza per
    coerenza con la statistica T = sum y^2 / lambda_cov. theta_min e' sulla
    scala del paper (convertito internamente)."""
    n = X.shape[0]
    theta_sigma = theta_min_to_sigma_scale(theta_min, n)
    q = QPCA(p=cfg.get("p"), eps_theta=cfg["eps_theta"], eps=cfg["eps"],
             delta=cfg["delta"], eta=cfg["eta"], theta_min=theta_sigma,
             sample_factor=cfg.get("sample_factor", 1.0), rng=rng)
    q.fit(X)
    out = {"components": q.components_,
           "eigenvalues": q.eigenvalues_ / (n - 1),
           "k": q.k_, "qpca": q}
    if theta_min is not None and q.minor_components_ is not None:
        out["minor_components"] = q.minor_components_
        out["minor_eigenvalues"] = q.minor_eigenvalues_ / (n - 1)
        out["q"] = q.q_
    return out
