"""Test della phase estimation consistente (Teorema B.5): errore limitato da
epsilon e consistenza (stessa uscita per chiamate ripetute)."""

import numpy as np

from qids.qsim.phase_estimation import (ConsistentPhaseEstimator,
                                        consistent_phase_estimation_sample)


def test_error_bounded_by_epsilon():
    rng = np.random.default_rng(0)
    eps = 0.5
    cpe = ConsistentPhaseEstimator(eps, rng)
    vals = rng.uniform(0, 100, size=1000)
    est = cpe(vals)
    assert np.all(np.abs(est - vals) <= eps + 1e-9)


def test_consistency_repeated_calls():
    rng = np.random.default_rng(1)
    cpe = ConsistentPhaseEstimator(0.3, rng)
    vals = np.array([1.234, 5.678, 9.012])
    e1 = cpe(vals)
    e2 = cpe(vals)
    assert np.allclose(e1, e2), "la PE consistente deve restituire sempre lo stesso valore"


def test_zero_epsilon_is_identity():
    rng = np.random.default_rng(2)
    cpe = ConsistentPhaseEstimator(0.0, rng)
    vals = np.array([1.0, 2.0, 3.0])
    assert np.allclose(cpe(vals), vals)


def test_estimates_nonnegative():
    rng = np.random.default_rng(3)
    cpe = ConsistentPhaseEstimator(1.0, rng)
    assert np.all(cpe(np.array([0.1, 0.2, 0.05])) >= 0)


def test_sampled_consistent_pe_close():
    rng = np.random.default_rng(4)
    # su una fase in [0,1) la stima consistente resta vicina al vero valore
    errs = [abs(consistent_phase_estimation_sample(0.3, 0.05, rng) - 0.3)
            for _ in range(50)]
    assert np.median(errs) < 0.1
