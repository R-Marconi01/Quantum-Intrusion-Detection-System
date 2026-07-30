"""Test di regressione sui bug corretti nella pipeline PCC/reconstruction:

* la scala di theta_min (bug che azzerava le componenti minori su dati
  standardizzati, facendo crollare la recall di PCC/Ensemble);
* l'Ensemble deve avere recall >= PCC quando l'attacco devia lungo una
  direzione a bassa varianza (che solo le minori catturano);
* la soglia della reconstruction loss non deve degenerare sul comportamento
  "segnala tutto come attacco".
"""

import numpy as np

from qids.models import PCC, EnsemblePCC, ReconstructionLossDetector, binary_metrics
from experiments.common import (classical_pca_model, quantum_pca_model,
                                theta_min_to_sigma_scale)


def _data_minor_attack(n_normal=4000, n_attack=2000, d=40, seed=0):
    """Normali con covarianza spread; attacchi shiftati lungo la direzione a
    minima varianza (li beccano solo le componenti minori)."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((d, d))
    cov = A @ A.T
    _, V = np.linalg.eigh(cov)
    low_dir = V[:, 0]
    Xn = rng.multivariate_normal(np.zeros(d), cov, size=n_normal)
    Xa = rng.multivariate_normal(np.zeros(d), cov, size=n_attack) + 8.0 * low_dir
    X = np.vstack([Xn, Xa])
    y = np.concatenate([np.zeros(n_normal), np.ones(n_attack)])
    mu, sd = Xn.mean(0), Xn.std(0)
    sd[sd == 0] = 1
    Xs = (X - mu) / sd
    return Xs[:1500], Xs, y


def test_theta_min_scale_conversion():
    # theta_min sulla scala del paper deve diventare theta_min*sqrt(n-1)
    assert np.isclose(theta_min_to_sigma_scale(np.sqrt(0.20), 5000),
                      np.sqrt(0.20) * np.sqrt(4999))
    assert theta_min_to_sigma_scale(None, 100) is None


def test_minor_components_nonempty_on_standardized_data():
    # regressione del bug: con theta_min=sqrt(0.20) le componenti minori
    # non devono risultare vuote sui dati standardizzati
    Xtr, _, _ = _data_minor_attack()
    cm = classical_pca_model(Xtr, 0.70, theta_min=np.sqrt(0.20))
    assert cm["q"] > 0, "nessuna componente minore selezionata (bug di scala)"
    qm = quantum_pca_model(Xtr, dict(p=0.70, eps_theta=1.0, eta=0.1, eps=1.0, delta=0.1),
                           np.random.default_rng(0), theta_min=np.sqrt(0.20))
    assert qm.get("q", 0) > 0


def test_pcc_minor_catches_low_variance_attack():
    Xtr, Xte, yte = _data_minor_attack()
    # il modello major-only non riesce a intercettare l'attacco a bassa varianza
    maj = classical_pca_model(Xtr, 0.70)
    r_major = binary_metrics(yte, PCC(maj["components"], maj["eigenvalues"])
                             .calibrate(Xtr, 0.10).predict(Xte))["recall"]
    # major+minor deve beccarlo (recall molto piu' alta)
    mm = classical_pca_model(Xtr, 0.70, theta_min=np.sqrt(0.20))
    r_mm = binary_metrics(yte, PCC(mm["components"], mm["eigenvalues"],
                                   mm["minor_components"], mm["minor_eigenvalues"])
                          .calibrate(Xtr, 0.10).predict(Xte))["recall"]
    assert r_mm > r_major + 20, f"minor non aiuta: major={r_major:.1f} mm={r_mm:.1f}"


def test_ensemble_recall_ge_pcc_on_pipeline():
    Xtr, Xte, yte = _data_minor_attack()
    qm = quantum_pca_model(Xtr, dict(p=0.70, eps_theta=1.0, eta=0.1, eps=1.0, delta=0.1),
                           np.random.default_rng(0), theta_min=np.sqrt(0.20))
    args = (qm["components"], qm["eigenvalues"],
            qm.get("minor_components"), qm.get("minor_eigenvalues"))
    r_pcc = binary_metrics(yte, PCC(*args).calibrate(Xtr, 0.10).predict(Xte))["recall"]
    r_ens = binary_metrics(yte, EnsemblePCC(*args).calibrate(Xtr, 0.10).predict(Xte))["recall"]
    assert r_ens >= r_pcc - 1e-9


def _data_offsubspace(n=6000, d=50, k_true=20, seed=1):
    """Normali in un sottospazio k-dim + poco rumore; anomalie con una forte
    componente FUORI dal sottospazio (le becca la reconstruction loss)."""
    rng = np.random.default_rng(seed)
    B = rng.standard_normal((k_true, d))
    Xn = rng.standard_normal((n, k_true)) @ B + 0.2 * rng.standard_normal((n, d))
    Xa = rng.standard_normal((n // 2, k_true)) @ B + 0.2 * rng.standard_normal((n // 2, d))
    Xa += 4.0 * rng.standard_normal((n // 2, d))       # rumore isotropo forte
    X = np.vstack([Xn, Xa])
    y = np.concatenate([np.zeros(n), np.ones(n // 2)])
    mu, sd = Xn.mean(0), Xn.std(0)
    sd[sd == 0] = 1
    Xs = (X - mu) / sd
    return Xs[:1500], Xs, y


def test_reconstruction_threshold_not_degenerate():
    # su dati separabili la soglia tarata su validation non deve flaggare tutto
    Xtr, X, y = _data_offsubspace()
    perm = np.random.default_rng(0).permutation(len(X))
    X, y = X[perm], y[perm]
    half = len(X) // 2
    Xval, yval, Xte, yte = X[:half], y[:half], X[half:], y[half:]
    cm = classical_pca_model(Xtr, 0.90)
    rec = ReconstructionLossDetector(cm["components"])
    rec.tune_threshold(Xval, yval)
    pred = rec.predict(Xte)
    assert pred.mean() < 0.95, "la soglia degenera a 'flag di tutto'"
    # e deve avere potere discriminante
    assert binary_metrics(yte, pred)["f1"] > 60
