"""Test delle formule di complessita' e della resource estimation QRAM."""

import numpy as np

from qids.complexity import (classical_randomized_pca, classical_full_svd,
                             quantum_binary_search_cost, quantum_topk_extraction_cost,
                             crossover_n)
from qids.complexity.qram import qram_resources, address_bits, effective_wallclock


def test_classical_costs_scale_with_n():
    assert classical_randomized_pca(2e6, 50, 6) > classical_randomized_pca(1e6, 50, 6)
    assert classical_full_svd(1e6, 50) == min(1e6 * 50**2, 1e6**2 * 50)


def test_quantum_independent_of_n_up_to_polylog():
    # il costo top-k cresce solo polilogaritmicamente in n
    c1 = quantum_topk_extraction_cost(50, 6, 20, 400, 5, 0.7, 1, 0.1, n=1e6)
    c2 = quantum_topk_extraction_cost(50, 6, 20, 400, 5, 0.7, 1, 0.1, n=1e12)
    assert c2 / c1 < 3.0  # solo un fattore log


def test_sample_factor_reduces_cost():
    full = quantum_topk_extraction_cost(50, 6, 20, 400, 5, 0.7, 1, 0.1)
    heur = quantum_topk_extraction_cost(50, 6, 20, 400, 5, 0.7, 1, 0.1, sample_factor=0.01)
    assert np.isclose(heur, full * 0.01)


def test_crossover_exists_for_large_n():
    k, spectral, mu, theta, p = 6, 20.0, 400.0, 5.0, 0.7
    q = lambda n, d: quantum_binary_search_cost(mu, 1, 0.1) + \
        quantum_topk_extraction_cost(d, k, spectral, mu, theta, p, 1, 0.1, n=n)
    c = lambda n, d: classical_randomized_pca(n, d, k)
    n_star = crossover_n(lambda n, d=50: c(n, d), lambda n, d=50: q(n, d), 50)
    assert np.isfinite(n_star) and n_star > 1e3


def test_qram_anchor_matches_paper():
    # al punto di ancoraggio (n=1e7, d=44) i numeri devono avvicinarsi al paper
    r = qram_resources(1e7, 44, regime="ottimistico")
    assert r["address_bits"] == 34
    assert np.isclose(r["t_query_s"], 1.07e-3, rtol=1e-6)
    assert np.isclose(r["physical_qubits"], 2.08e14, rtol=1e-6)


def test_qram_scales_with_size():
    small = qram_resources(1e6, 44)["physical_qubits"]
    big = qram_resources(1e9, 44)["physical_qubits"]
    assert big > small


def test_effective_wallclock_speedup():
    tq, tc, speed = effective_wallclock(1e8, 1e10, t_query_s=1.07e-3)
    assert tq > 0 and tc > 0
    # con latenza QRAM ms vs RAM ns il vantaggio effettivo e' molto ridotto
    assert speed < 1e10 / 1e8
