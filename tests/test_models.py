"""Test dei modelli di anomaly detection e delle metriche."""

import numpy as np

from qids.models import PCC, EnsemblePCC, ReconstructionLossDetector, binary_metrics


def _toy_pca(d=10, k=3, seed=0):
    rng = np.random.default_rng(seed)
    comps = np.linalg.qr(rng.standard_normal((d, d)))[0][:k]
    eig = np.sort(rng.uniform(0.5, 5, size=k))[::-1]
    return comps, eig


def _toy_data(d=10, seed=1):
    rng = np.random.default_rng(seed)
    normal = rng.standard_normal((500, d))
    attack = rng.standard_normal((200, d)) * 4 + 6  # spostati e dispersi
    X = np.vstack([normal, attack])
    y = np.concatenate([np.zeros(500), np.ones(200)])
    return X, y, normal


def test_metrics_basic():
    m = binary_metrics([0, 0, 1, 1], [0, 1, 1, 1])
    assert m["recall"] == 100.0
    assert 60 < m["precision"] < 70   # 2/3


def test_pcc_detects_attacks():
    comps, eig = _toy_pca()
    X, y, normal = _toy_data()
    pcc = PCC(comps, eig).calibrate(normal, alpha=0.05)
    m = binary_metrics(y, pcc.predict(X))
    assert m["recall"] > 50


def test_pcc_alpha_increases_recall():
    comps, eig = _toy_pca()
    X, y, normal = _toy_data()
    r_lo = binary_metrics(y, PCC(comps, eig).calibrate(normal, 0.01).predict(X))["recall"]
    r_hi = binary_metrics(y, PCC(comps, eig).calibrate(normal, 0.20).predict(X))["recall"]
    assert r_hi >= r_lo


def test_ensemble_more_criteria_than_pcc():
    comps, eig = _toy_pca()
    _, _, normal = _toy_data()
    ens = EnsemblePCC(comps, eig).calibrate(normal, 0.05)
    assert len(ens.thresholds_) == 3  # solo major: dot, coseno, correlazione


def test_ensemble_recall_ge_pcc():
    comps, eig = _toy_pca()
    X, y, normal = _toy_data()
    r_pcc = binary_metrics(y, PCC(comps, eig).calibrate(normal, 0.05).predict(X))["recall"]
    r_ens = binary_metrics(y, EnsemblePCC(comps, eig).calibrate(normal, 0.05).predict(X))["recall"]
    assert r_ens >= r_pcc - 1e-9


def test_reconstruction_threshold_tuning():
    comps, _ = _toy_pca()
    X, y, _ = _toy_data()
    rec = ReconstructionLossDetector(comps)
    t, f1 = rec.tune_threshold(X, y)
    assert t is not None and f1 > 0
    m = binary_metrics(y, rec.predict(X))
    assert m["f1"] > 0
