"""Formule di costo per il confronto classico vs quantistico (Step 3).

Le convenzioni usate (vale la pena riportarle anche in tesi) sono:
* costanti moltiplicative poste a 1 e logaritmi naturali;
* i costi quantistici sono espressi in query alla QRAM, quelli classici in
  operazioni elementari del modello RAM; il confronto ha senso sotto
  l'assunzione, discussa nella Sez. 4.1.2 del paper, che una query QRAM
  efficiente costi quanto un accesso alla memoria classica;
* fra i fattori polilogaritmici nascosti nella notazione O-tilde teniamo quelli
  gia' esplicitati negli enunciati dei teoremi (log k, log d) e, per i costi
  quantistici, un fattore log(n d) per l'accesso alla memoria.

I costi quantistici dipendono da n solo in modo polilogaritmico, quelli classici
in modo lineare: e' questa asimmetria a produrre i crossover della Figura 4 del
paper.
"""

import numpy as np

__all__ = ["classical_randomized_pca", "classical_full_svd",
           "quantum_binary_search_cost", "quantum_topk_extraction_cost",
           "quantum_leastq_extraction_cost", "quantum_pcc_major_cost",
           "quantum_pcc_major_minor_cost", "crossover_n"]


# ------------------------------------------------------------------ classico

def classical_randomized_pca(n, d, k):
    """PCA randomizzata (Halko et al.): O(n d k log k). Usata quando servono
    solo le componenti maggiori (Sez. 5.3)."""
    return n * d * k * np.log(k)


def classical_full_svd(n, d):
    """SVD completa: O(min(n d^2, n^2 d)). Necessaria per le componenti
    minori (Sez. 5.4)."""
    n = np.asarray(n, dtype=float)
    d = np.asarray(d, dtype=float)
    return np.minimum(n * d**2, n**2 * d)


# ---------------------------------------------------------------- quantistico

def _polylog_access(n, d):
    """Fattore polilog di accesso alla QRAM incluso nei costi quantistici."""
    return np.log(np.asarray(n, dtype=float) * np.asarray(d, dtype=float))


def quantum_binary_search_cost(mu, eps_theta, eta):
    """Teorema B.8: O~( mu/(eps*eta) * log(mu/eps) )."""
    return mu / (eps_theta * eta) * np.log(mu / eps_theta)


def quantum_topk_extraction_cost(d, k, spectral, mu, theta, p, eps, delta,
                                 n=None, sample_factor=1.0):
    """Teorema B.9 (vettori singolari destri + valori):
    O~( d k ||X|| mu log(k) log(d) / (theta sqrt(p) eps delta^2) ).

    ``sample_factor`` < 1 modella l'euristica di tomografia dell'Appendice C
    (riduce il costo dello stesso fattore con cui riduce le misure).
    """
    cost = (d * k * spectral * mu * np.log(k if k > 1 else 2) * np.log(d)
            / (theta * np.sqrt(p) * eps * delta**2)) * sample_factor
    if n is not None:
        cost = cost * _polylog_access(n, d) / np.log(d)  # evita doppio log(d)
    return cost


def quantum_leastq_extraction_cost(d, q, mu, theta_min, sigma_min, p_min,
                                   eps, delta, n=None):
    """Estrazione least-q (variante del Teorema B.9 citata in Sez. 5.1):
    O~( (theta_min/sigma_min) * (mu/eps) * q d / (sqrt(p_min) delta^2) ).

    Nota: il testo del paper riporta O~(theta_min/sigma_min * mu/eps *
    q d / sqrt(p_min)); includiamo il fattore 1/delta^2 della tomografia,
    necessario per leggere classicamente i q vettori (stessa struttura del
    caso top-k). Ipotesi documentata, da discutere in tesi.
    """
    cost = (theta_min / sigma_min) * (mu / eps) * q * d / (np.sqrt(p_min) * delta**2)
    if n is not None:
        cost = cost * _polylog_access(n, d)
    return cost


def quantum_pcc_major_cost(n, d, k, spectral, mu, theta, p, eps_theta, eta,
                           eps, delta, sample_factor=1.0):
    """Costo totale QPCA major-only (Sez. 5.3): binary search + top-k."""
    return (quantum_binary_search_cost(mu, eps_theta, eta)
            + quantum_topk_extraction_cost(d, k, spectral, mu, theta, p, eps,
                                           delta, n=n, sample_factor=sample_factor))


def quantum_pcc_major_minor_cost(n, d, k, q, spectral, mu, theta, p,
                                 theta_min, sigma_min, p_min,
                                 eps_theta, eta, eps, delta, sample_factor=1.0):
    """Costo totale QPCA major+minor (Sez. 5.4)."""
    return (quantum_pcc_major_cost(n, d, k, spectral, mu, theta, p, eps_theta,
                                   eta, eps, delta, sample_factor)
            + quantum_leastq_extraction_cost(d, q, mu, theta_min, sigma_min,
                                             p_min, eps, delta, n=n))


# ------------------------------------------------------------------ crossover

def crossover_n(classical_fn, quantum_fn, d, n_grid=None):
    """Trova il minimo n della griglia per cui quantum_fn(n, d) <
    classical_fn(n, d). Restituisce np.nan se non esiste nella griglia."""
    if n_grid is None:
        n_grid = np.logspace(3, 14, 2000)
    cq = quantum_fn(n_grid, d)
    cc = classical_fn(n_grid, d)
    adv = np.where(cq < cc)[0]
    return float(n_grid[adv[0]]) if adv.size else float("nan")
