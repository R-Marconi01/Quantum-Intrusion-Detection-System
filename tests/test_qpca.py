"""Test della QPCA (Teoremi B.8+B.9) e dei parametri del dataset (Def. B.3)."""

import numpy as np

from qids.qsim import QPCA
from qids.qsim.params import mu, best_mu, frobenius_norm, dataset_parameters
from qids.qsim.qpca import quantum_binary_search_theta


def _dataset(n=2000, d=15, rank=8, seed=0):
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((n, rank))
    V = rng.standard_normal((rank, d))
    X = U @ V
    return (X - X.mean(0)) / (X.std(0) + 1e-9)


def test_qpca_recovers_components_no_error():
    X = _dataset()
    q = QPCA(p=0.9, eps_theta=0, eps=0, delta=0, eta=0.2,
             use_tomography=False, seed=0).fit(X)
    # senza errori le componenti coincidono con la PCA classica (a meno del segno)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    for i in range(q.k_):
        cos = abs(np.dot(q.components_[i], Vt[i]))
        assert cos > 0.99, f"componente {i}: |cos|={cos:.3f}"


def test_qpca_tomography_error_bounded():
    X = _dataset()
    q = QPCA(p=0.8, eps_theta=0.5, eps=0.5, delta=0.15, eta=0.2, seed=1).fit(X)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    # ogni componente stimata e' entro ~delta dalla vera (a meno del segno)
    for i in range(q.k_):
        v = Vt[i]
        e = min(np.linalg.norm(q.components_[i] - v),
                np.linalg.norm(q.components_[i] + v))
        assert e <= 0.4, f"componente {i}: errore {e:.3f}"


def test_binary_search_selects_variance():
    X = _dataset()
    sigma = np.linalg.svd(X, compute_uv=False)
    theta, p_theta = quantum_binary_search_theta(sigma, p=0.8, eta=0.15)
    assert abs(p_theta - 0.8) <= 0.15
    assert 0 < theta < sigma.max()


def test_binary_search_raises_when_infeasible():
    import pytest
    sigma = np.array([10.0, 1.0, 0.5])
    with pytest.raises(ValueError):
        quantum_binary_search_theta(sigma, p=0.999, eta=0.001)


def test_mu_le_frobenius():
    X = _dataset()
    fro = frobenius_norm(X)
    mu_min, kind, _ = best_mu(X)
    assert mu_min <= fro + 1e-6


def test_dataset_parameters_keys():
    X = _dataset()
    p = dataset_parameters(X, p_target=0.7)
    for key in ("mu", "spectral_norm", "sigma_min", "condition_number_eff", "k", "theta"):
        assert key in p
    assert p["k"] >= 1


def test_reconstruction_sse_nonnegative():
    X = _dataset()
    q = QPCA(p=0.7, eps_theta=0.5, eps=0.5, delta=0.1, eta=0.2, seed=2).fit(X)
    sse = q.reconstruction_sse(X)
    assert np.all(sse >= 0)
