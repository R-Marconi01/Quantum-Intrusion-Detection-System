"""Tomografia di stati puri in norma l2 e l-inf (Teorema B.4 del paper).

Implementa in forma vettorizzata l'algoritmo 4.1 di Kerenidis & Prakash,
"A Quantum Interior Point Method for LPs and SDPs", lo stesso che gli autori del
paper simulano nel loro fork di sq-learn.

L'osservazione che rende trattabile la simulazione e' la seguente: misurare N
volte sulla base computazionale equivale a estrarre da una distribuzione
multinomiale sui d esiti, quindi basta ``rng.multinomial(N, x**2)``, che costa
O(d) e non O(N). In questo modo si simulano tomografie con N ~ 1e8 misure in una
frazione di secondo.

L'euristica dell'Appendice C del paper si ottiene passando ``sample_factor < 1``:
si usano solo ``sample_factor * N_teorico`` misure (per esempio s/100).
"""

import numpy as np

__all__ = ["n_measurements_l2", "n_measurements_linf", "tomography_l2",
           "tomography_linf", "tomography_matrix"]


def n_measurements_l2(d: int, delta: float) -> int:
    """Bound teorico N = 36 * d * ln(d) / delta^2 (Teorema B.4, norma l2)."""
    return int(np.ceil(36.0 * d * np.log(d) / delta**2))


def n_measurements_linf(d: int, delta: float) -> int:
    """Bound teorico N = 36 * ln(d) / delta^2 (Teorema B.4, norma l-inf)."""
    return int(np.ceil(36.0 * np.log(d) / delta**2))


def _measure_amplitudes(x: np.ndarray, n_meas: int, rng: np.random.Generator):
    """Parte 1 dell'algoritmo 4.1: stima dei moduli delle ampiezze.

    Misura n_meas volte lo stato |x> sulla base computazionale e stima
    p_i = x_i^2 con lo stimatore di Wald, restituendo sqrt(p_i).
    """
    counts = rng.multinomial(n_meas, x**2 / np.sum(x**2))
    return np.sqrt(counts / n_meas)


def _measure_signs(x: np.ndarray, amp: np.ndarray, n_meas: int,
                   rng: np.random.Generator) -> np.ndarray:
    """Parte 2 dell'algoritmo 4.1: stima dei segni.

    Prepara lo stato (1/2) * sum_i [ (x_i + amp_i)|i,0> + (x_i - amp_i)|i,1> ]
    e lo misura n_meas volte. Il segno di x_i e' stimato positivo se il
    conteggio dell'esito (i,0) supera 0.4 * amp_i^2 * n_meas (regola di
    Kerenidis-Prakash, identica a quella del codice sq-learn degli autori).
    """
    probs = np.concatenate([(x + amp) ** 2, (x - amp) ** 2]) / 4.0
    probs = probs / probs.sum()  # rinormalizza (amp e' una stima, non x)
    counts = rng.multinomial(n_meas, probs)
    d = x.size
    positive = counts[:d] > 0.4 * amp**2 * n_meas
    return np.where(positive, 1.0, -1.0)


def tomography_l2(x, delta: float, rng: np.random.Generator,
                  sample_factor: float = 1.0, n_measurements: int | None = None,
                  renormalize: bool = True) -> np.ndarray:
    """Tomografia l2 (Teorema B.4): restituisce x_hat con ||x_hat - x||_2 <= delta
    con probabilita' >= 1 - 1/poly(d).

    Parameters
    ----------
    x : array (d,)
        Vettore da stimare (viene normalizzato a norma unitaria).
    delta : float
        Errore target in norma l2.
    rng : np.random.Generator
        Generatore per la riproducibilita'.
    sample_factor : float, default 1.0
        Frazione delle misure teoriche da usare. ``sample_factor=0.01``
        riproduce l'euristica s/100 dell'Appendice C del paper.
    n_measurements : int, optional
        Numero di misure esplicito; se dato, ignora delta e sample_factor.
    renormalize : bool, default True
        Se True restituisce un vettore a norma unitaria (come da teorema).
    """
    x = np.asarray(x, dtype=float)
    x = x / np.linalg.norm(x)
    d = x.size
    if n_measurements is None:
        n_measurements = max(1, int(np.ceil(sample_factor * n_measurements_l2(d, delta))))
    amp = _measure_amplitudes(x, n_measurements, rng)
    signs = _measure_signs(x, amp, n_measurements, rng)
    x_hat = amp * signs
    norm = np.linalg.norm(x_hat)
    if renormalize and norm > 0:
        x_hat = x_hat / norm
    return x_hat


def tomography_linf(x, delta: float, rng: np.random.Generator,
                    sample_factor: float = 1.0,
                    n_measurements: int | None = None) -> np.ndarray:
    """Tomografia l-inf (Teorema B.4): ||x_hat - x||_inf <= delta usando
    N = 36 log(d) / delta^2 misure."""
    x = np.asarray(x, dtype=float)
    x = x / np.linalg.norm(x)
    d = x.size
    if n_measurements is None:
        n_measurements = max(1, int(np.ceil(sample_factor * n_measurements_linf(d, delta))))
    amp = _measure_amplitudes(x, n_measurements, rng)
    signs = _measure_signs(x, amp, n_measurements, rng)
    return amp * signs


def tomography_matrix(V, delta: float, rng: np.random.Generator,
                      sample_factor: float = 1.0) -> np.ndarray:
    """Applica la tomografia l2 riga per riga a una matrice (k, d) di vettori
    (tipicamente le componenti principali)."""
    V = np.atleast_2d(np.asarray(V, dtype=float))
    return np.array([tomography_l2(v, delta, rng, sample_factor) for v in V])
