"""Phase estimation e phase estimation consistente (Teorema B.5).

Il modulo offre due livelli di fedelta':

1. ``phase_estimation_sample``: campiona dalla vera distribuzione di uscita
   della phase estimation testuale (kernel di Fejer/Dirichlet), come nel codice
   sq-learn degli autori. Serve a studiare la subroutine di per se'.

2. ``ConsistentPhaseEstimator``: e' il modello di errore *consistente* usato
   negli esperimenti sui dataset. La versione consistente (Ta-Shma; Kerenidis
   et al.) garantisce che chiamate ripetute sullo stesso autovalore
   restituiscano sempre la stessa stima, con |sigma_hat - sigma| <= eps. La
   simuliamo con una griglia di passo eps e un offset casuale, fissato una volta
   per ogni run: entro il run e' deterministica (da qui la consistenza) e
   l'errore e' limitato da eps per costruzione.
"""

import numpy as np

__all__ = ["phase_estimation_sample", "consistent_phase_estimation_sample",
           "ConsistentPhaseEstimator"]


def phase_estimation_sample(omega: float, epsilon: float,
                            rng: np.random.Generator,
                            gamma: float = 0.1) -> float:
    """Campiona l'uscita della phase estimation per una fase omega in [0, 1).

    Usa m = ceil(log2(1/eps)) + ceil(log2(2 + 1/(2*gamma))) qubit
    (Nielsen & Chuang, eq. 5.35) e la distribuzione esatta
    P(k) = |sin(pi(M*omega - k)) / (M sin(pi(omega - k/M)))|^2.
    """
    m = int(np.ceil(np.log2(1.0 / epsilon)) + np.ceil(np.log2(2.0 + 1.0 / (2.0 * gamma))))
    M = 2 ** m
    if np.isclose(omega, 1.0):
        return (M - 1) / M
    k = np.arange(M)
    num = np.sin((M * omega - k) * np.pi)
    den = M * np.sin((omega - k / M) * np.pi)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.abs(num / den) ** 2
    p[~np.isfinite(p)] = 1.0  # caso M*omega intero
    p = p / p.sum()
    return rng.choice(k, p=p) / M


def consistent_phase_estimation_sample(omega: float, epsilon: float,
                                       rng: np.random.Generator,
                                       gamma: float = 0.1) -> float:
    """Versione consistente 'alla Ta-Shma' su singola fase: esegue la phase
    estimation con precisione piu' fine e arrotonda su una griglia di passo
    epsilon con offset deterministico (come in sq-learn)."""
    n = int(np.ceil(np.log2(1.0 / epsilon)) + np.ceil(np.log2(2.0 + 1.0 / (2.0 * gamma))))
    C = gamma / n
    delta_prime = epsilon * C / 2.0
    L = np.floor(2.0 / C)
    shift = int(L / 2) + 1
    edges = np.arange(-1.0 - shift * delta_prime, 1.0 + epsilon - shift * delta_prime, epsilon)
    edges = np.append(edges, 1.0 + epsilon - shift * delta_prime)
    pe = phase_estimation_sample(omega, delta_prime, rng, gamma)
    idx = int(np.searchsorted(edges, pe))
    est = (edges[idx - 1] + edges[min(idx, len(edges) - 1)]) / 2.0
    return max(est, 0.0)


class ConsistentPhaseEstimator:
    """Modello d'errore della phase estimation consistente su valori singolari.

    Arrotonda ogni valore su una griglia di passo ``epsilon`` con offset
    casuale estratto una volta alla costruzione. Garantisce:

    * |estimate(s) - s| <= epsilon per ogni s (errore limitato);
    * estimate(s) identico per chiamate ripetute (consistenza), la proprieta'
      che distingue la consistent PE dalla PE standard ed evita che il
      threshold theta selezioni insiemi diversi di componenti a ogni query.

    I valori singolari di X non sono fasi in [0,1): la QPCA (Bellante et al.)
    stima sigma_i / mu(X) come fase; l'errore eps sulla fase si traduce in un
    errore assoluto sulla scala dei sigma. Qui modelliamo direttamente
    l'errore assoluto sui sigma, come fanno gli autori in sq-learn.
    """

    def __init__(self, epsilon: float, rng: np.random.Generator):
        if epsilon < 0:
            raise ValueError("epsilon deve essere >= 0")
        self.epsilon = float(epsilon)
        self.offset = float(rng.uniform(0.0, epsilon)) if epsilon > 0 else 0.0

    def estimate(self, values):
        """Stima consistente: arrotonda sulla griglia {offset + j*eps}."""
        values = np.asarray(values, dtype=float)
        if self.epsilon == 0:
            return values.copy()
        est = np.round((values - self.offset) / self.epsilon) * self.epsilon + self.offset
        return np.maximum(est, 0.0)

    def __call__(self, values):
        return self.estimate(values)
