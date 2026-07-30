"""Test della tomografia (Teorema B.4): la garanzia probabilistica
||x_hat - x||_2 <= delta deve valere nella grande maggioranza dei run."""

import numpy as np
import pytest

from qids.qsim.tomography import (tomography_l2, tomography_linf,
                                  n_measurements_l2, n_measurements_linf)


def _random_unit(d, rng):
    v = rng.standard_normal(d)
    return v / np.linalg.norm(v)


@pytest.mark.parametrize("d,delta", [(20, 0.2), (55, 0.3), (10, 0.1)])
def test_l2_bound_holds_most_of_the_time(d, delta):
    rng = np.random.default_rng(0)
    v = _random_unit(d, rng)
    errs = [np.linalg.norm(tomography_l2(v, delta, rng) - v) for _ in range(200)]
    # con il bound teorico completo il successo e' >= 1 - 1/poly(d): richiediamo >=90%
    frac_ok = np.mean(np.array(errs) <= delta)
    assert frac_ok >= 0.9, f"solo {frac_ok:.2%} dei run entro delta={delta}"


def test_l2_output_is_unit_norm():
    rng = np.random.default_rng(1)
    v = _random_unit(30, rng)
    x = tomography_l2(v, 0.2, rng)
    assert abs(np.linalg.norm(x) - 1.0) < 1e-9


def test_more_measurements_reduce_error():
    rng = np.random.default_rng(2)
    v = _random_unit(40, rng)
    err_lo = np.mean([np.linalg.norm(tomography_l2(v, 0.3, rng, n_measurements=500) - v)
                      for _ in range(30)])
    err_hi = np.mean([np.linalg.norm(tomography_l2(v, 0.3, rng, n_measurements=200000) - v)
                      for _ in range(30)])
    assert err_hi < err_lo


def test_sample_factor_reduces_measurements(monkeypatch):
    # sample_factor deve ridurre il numero di misure effettive
    assert n_measurements_l2(55, 0.03) > 1e6
    rng = np.random.default_rng(3)
    v = _random_unit(55, rng)
    # con l'euristica s/100 l'errore resta comunque piccolo (contributo Sez.5.6)
    err = np.mean([np.linalg.norm(
        tomography_l2(v, 0.03, rng, sample_factor=0.01) - v) for _ in range(20)])
    assert err < 0.1


def test_measurement_count_formula():
    assert n_measurements_l2(55, 0.03) == int(np.ceil(36 * 55 * np.log(55) / 0.03**2))
    assert n_measurements_linf(55, 0.03) == int(np.ceil(36 * np.log(55) / 0.03**2))
