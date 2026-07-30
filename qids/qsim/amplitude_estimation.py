"""Amplitude estimation (Teorema B.6, Brassard et al.) e stima di distanze
(Teorema B.7), simulate campionando la distribuzione di uscita esatta.
"""

import numpy as np

__all__ = ["amplitude_estimation", "median_evaluation", "inner_product_estimation",
           "distance_estimation_noise"]


def amplitude_estimation(a: float, epsilon: float, rng: np.random.Generator,
                         M: int | None = None) -> float:
    """Stima l'ampiezza a in [0,1] con la distribuzione di uscita esatta di
    amplitude estimation (Brassard et al., Thm 12).

    Con M = ceil(pi/(2 eps) * (1 + sqrt(1 + 4 eps))) applicazioni di U e V,
    l'uscita a_tilde soddisfa |a_tilde - a| <= 2 pi sqrt(a(1-a))/M + pi^2/M^2
    con probabilita' >= 8/pi^2.
    """
    if not 0.0 <= a <= 1.0:
        raise ValueError("a deve essere in [0, 1]")
    if M is None:
        M = int(np.ceil((np.pi / (2.0 * epsilon)) * (1.0 + np.sqrt(1.0 + 4.0 * epsilon))))
    if a == 0.0:
        return 0.0
    if a == 1.0 and M % 2 == 0:
        return 1.0
    theta_a = np.arcsin(np.sqrt(a)) / np.pi  # in [0, 1/2]
    j = np.arange(M)
    theta_j = j / M
    # distanza sul cerchio unitario delle fasi
    diff = theta_j - theta_a
    dist = np.minimum(np.abs(diff - np.floor(diff)), np.abs(diff - np.ceil(diff)))
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.abs(np.sin(M * dist * np.pi) / (M * np.sin(dist * np.pi))) ** 2
    p[dist == 0] = 1.0
    p = p / p.sum()
    theta_tilde = rng.choice(theta_j, p=p)
    return float(np.sin(np.pi * theta_tilde) ** 2)


def median_evaluation(fn, gamma: float, rng: np.random.Generator, Q: int | None = None):
    """Amplifica la probabilita' di successo di una routine stocastica
    prendendo la mediana di Q esecuzioni; Q = O(log(1/gamma))."""
    if Q is None:
        z = np.log(1.0 / gamma) / (2.0 * (8.0 / np.pi**2 - 0.5) ** 2)
        Q = int(np.ceil(z))
        if Q % 2 == 0:
            Q += 1
    return float(np.median([fn() for _ in range(Q)]))


def inner_product_estimation(x, y, epsilon: float, rng: np.random.Generator,
                             gamma: float = 0.1) -> float:
    """Robust Inner Product Estimation (Kerenidis et al.): stima <x, y> con
    errore eps * max(1, |<x,y>|) usando amplitude estimation su un circuito
    di Hadamard-test modificato."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    nx2, ny2 = np.linalg.norm(x) ** 2, np.linalg.norm(y) ** 2
    ip = float(np.inner(x, y))
    a = (nx2 + ny2 - 2.0 * ip) / (2.0 * (nx2 + ny2))
    a = min(max(a, 0.0), 1.0)
    eps_a = epsilon * max(1.0, abs(ip)) / (nx2 + ny2)
    a_tilde = median_evaluation(
        lambda: amplitude_estimation(a, eps_a, rng), gamma=gamma, rng=rng)
    return (nx2 + ny2) * (1.0 - 2.0 * a_tilde) / 2.0


def distance_estimation_noise(d2, epsilon: float, rng: np.random.Generator):
    """Modello d'errore vettorizzato del Teorema B.7 per q-means: restituisce
    stime delle distanze al quadrato con |d2_hat - d2| <= eps (rumore uniforme
    troncato, modello pessimistico dell'amplitude estimation con mediana).

    Usato al posto della simulazione punto-per-punto quando il numero di
    coppie (punto, centroide) rende improponibile campionare la distribuzione
    esatta di amplitude estimation per ciascuna coppia.
    """
    d2 = np.asarray(d2, dtype=float)
    noise = rng.uniform(-epsilon, epsilon, size=d2.shape)
    return np.maximum(d2 + noise, 0.0)
