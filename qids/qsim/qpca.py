"""QPCA simulata: binary search quantistica per theta (Teorema B.8) ed
estrazione top-k / least-q di componenti principali (Teorema B.9).

Pipeline (Figura 3 del paper):

1. SVD classica di X (e' la "verita'"): sigma_i, v_i.
2. Binary search quantistica per theta: le sigma sono note solo a meno di
   errore eps_theta (consistent phase estimation); theta e' scelto in modo che
   le componenti con sigma_hat >= theta spieghino varianza p a meno di eta.
3. Estrazione: le sigma sono ristimate con errore eps (consistent PE), le
   componenti selezionate sono lette con tomografia l2 a errore delta
   (Teorema B.4), eventualmente con l'euristica sample_factor (Appendice C).

Gli autovalori restituiti sono lambda_hat = sigma_hat^2, coerentemente con il
Teorema B.9 (errore 2*eps*sqrt(lambda) + eps^2 sui factor score).
"""

import numpy as np

from .phase_estimation import ConsistentPhaseEstimator
from .tomography import tomography_l2

__all__ = ["quantum_binary_search_theta", "QPCA"]


def _svd_right(X):
    """SVD 'economica' via matrice di Gram quando n >> d (costo O(n d^2) ma
    con memoria O(d^2)), altrimenti SVD standard. Restituisce (sigma, V^T)."""
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    if n > 10 * d:
        G = X.T @ X
        evals, evecs = np.linalg.eigh(G)
        order = np.argsort(evals)[::-1]
        evals = np.clip(evals[order], 0.0, None)
        sigma = np.sqrt(evals)
        Vt = evecs[:, order].T
    else:
        _, sigma, Vt = np.linalg.svd(X, full_matrices=False)
    return sigma, Vt


def quantum_binary_search_theta(sigma_hat, p: float, eta: float,
                                minor: bool = False) -> tuple[float, float]:
    """Teorema B.8: trova theta tale che le componenti selezionate spieghino
    varianza p a meno di eta, lavorando sulle stime sigma_hat (gia' affette
    dall'errore eps_theta della consistent phase estimation).

    Con ``minor=False`` seleziona {i : sigma_hat_i >= theta} (top-k);
    con ``minor=True``  seleziona {i : sigma_hat_i <  theta} (least-q,
    la variante 'flip della condizione' citata nel paper).

    Restituisce (theta, p_theta). Solleva ValueError se nessun theta
    soddisfa |p_theta - p| <= eta (il teorema prevede la 'detection' di
    questo caso).
    """
    sigma_hat = np.sort(np.asarray(sigma_hat, dtype=float))[::-1]
    lam = sigma_hat**2
    total = lam.sum()
    ratios = np.cumsum(lam) / total  # varianza spiegata dai top-j
    if minor:
        explained = 1.0 - ratios  # varianza spiegata dalle componenti sotto soglia
    else:
        explained = ratios
    j = int(np.argmin(np.abs(explained - p)))
    p_theta = float(explained[j])
    if abs(p_theta - p) > eta:
        raise ValueError(
            f"Nessun theta con |p_theta - p| <= eta: migliore p_theta={p_theta:.4f} "
            f"per p={p}, eta={eta}")
    # theta a meta' strada tra la j-esima sigma e la successiva
    lo = sigma_hat[j + 1] if j + 1 < sigma_hat.size else 0.0
    theta = float((sigma_hat[j] + lo) / 2.0)
    return theta, p_theta


class QPCA:
    """PCA con modello d'errore quantistico (Teoremi B.8 + B.9).

    Parameters
    ----------
    p : float, optional
        Varianza da spiegare con le componenti maggiori. Se None, va passato
        ``theta`` esplicito.
    eps_theta : float
        Errore sulla stima dei valori singolari durante la binary search.
    eps : float
        Errore sulla stima dei valori singolari in estrazione
        (|sigma_hat - sigma| <= eps).
    delta : float
        Errore l2 sulle componenti principali (||e_hat - e||_2 <= delta).
    eta : float
        Tolleranza sulla varianza spiegata (|p_theta - p| <= eta).
    theta : float, optional
        Soglia esplicita sui valori singolari (salta la binary search).
    theta_min : float, optional
        Soglia per l'estrazione delle componenti minori (least-q).
    p_min_target : float, optional
        In alternativa a theta_min: varianza target delle componenti minori.
    sample_factor : float, default 1.0
        Frazione delle misure di tomografia (euristica Appendice C:
        sample_factor=0.01 per s/100).
    use_tomography : bool, default True
        Se False, le componenti sono restituite senza rumore di tomografia
        (utile per isolare l'effetto degli altri errori).
    seed / rng : per la riproducibilita'.

    Attributes (dopo fit)
    ---------------------
    components_, eigenvalues_, singular_values_ : modello maggiore.
    k_ : numero di componenti maggiori estratte.
    theta_ : soglia usata.
    minor_components_, minor_eigenvalues_, q_ : modello minore (se richiesto).
    explained_variance_ratio_p_ : varianza spiegata stimata dal modello.
    true_singular_values_ : sigma esatti (per analisi dell'errore).
    """

    def __init__(self, p=None, eps_theta=1.0, eps=1.0, delta=0.1, eta=0.1,
                 theta=None, theta_min=None, p_min_target=None,
                 sample_factor=1.0, use_tomography=True, seed=None, rng=None):
        self.p = p
        self.eps_theta = eps_theta
        self.eps = eps
        self.delta = delta
        self.eta = eta
        self.theta = theta
        self.theta_min = theta_min
        self.p_min_target = p_min_target
        self.sample_factor = sample_factor
        self.use_tomography = use_tomography
        self.rng = rng if rng is not None else np.random.default_rng(seed)

    # ------------------------------------------------------------------ fit
    def fit(self, X):
        if self.p is None and self.theta is None:
            raise ValueError("Specificare p (binary search) oppure theta esplicito")
        sigma, Vt = _svd_right(X)
        nonzero = sigma > max(1e-12, 1e-12 * sigma.max())
        sigma, Vt = sigma[nonzero], Vt[nonzero]
        self.true_singular_values_ = sigma
        lam_total = float(np.sum(sigma**2))

        # --- Teorema B.8: binary search per theta sulle stime a errore eps_theta
        if self.theta is None:
            cpe_bs = ConsistentPhaseEstimator(self.eps_theta, self.rng)
            sigma_bs = cpe_bs(sigma)
            self.theta_, self.p_theta_ = quantum_binary_search_theta(
                sigma_bs, self.p, self.eta)
        else:
            self.theta_ = float(self.theta)
            self.p_theta_ = None

        # --- Teorema B.9: stima di sigma con errore eps e selezione top-k
        self._cpe_extract = ConsistentPhaseEstimator(self.eps, self.rng)
        sigma_hat = self._cpe_extract(sigma)
        top = sigma_hat >= self.theta_
        if not np.any(top):
            raise ValueError(f"Nessuna componente con sigma_hat >= theta={self.theta_}")
        self.k_ = int(np.sum(top))
        self.singular_values_ = sigma_hat[top]
        self.eigenvalues_ = self.singular_values_**2
        self.explained_variance_ratio_p_ = float(np.sum(sigma_hat[top] ** 2)
                                                 / np.sum(sigma_hat**2))
        self.components_ = self._read_out(Vt[top])

        # --- variante least-q (minor components), se richiesta
        self.minor_components_ = None
        self.minor_eigenvalues_ = None
        self.q_ = 0
        theta_min = self.theta_min
        if theta_min is None and self.p_min_target is not None:
            theta_min, _ = quantum_binary_search_theta(
                sigma_hat, self.p_min_target, self.eta, minor=True)
        if theta_min is not None:
            self.theta_min_ = float(theta_min)
            # escludi il null-space numerico (sigma arrotondati a 0 dalla PE):
            # le componenti minori sono quelle a piccola-ma-nonnulla varianza
            bottom = (sigma_hat < self.theta_min_) & (sigma_hat > 0)
            self.q_ = int(np.sum(bottom))
            if self.q_ > 0:
                # componenti ordinate dalla piu' piccola (convenzione Shyu: r-q+1..r)
                self.minor_eigenvalues_ = sigma_hat[bottom] ** 2
                self.minor_components_ = self._read_out(Vt[bottom])
        return self

    def _read_out(self, V_rows):
        """Lettura classica delle componenti: tomografia l2 (Thm B.4)."""
        if not self.use_tomography or self.delta == 0:
            return V_rows.copy()
        return np.array([
            tomography_l2(v, self.delta, self.rng, self.sample_factor)
            for v in V_rows])

    # ------------------------------------------------------- trasformazioni
    def transform(self, X):
        return np.asarray(X, dtype=float) @ self.components_.T

    def inverse_transform(self, Y):
        return np.asarray(Y, dtype=float) @ self.components_

    def reconstruction_sse(self, X):
        """Somma dei quadrati degli errori di ricostruzione per campione."""
        X = np.asarray(X, dtype=float)
        R = X - self.inverse_transform(self.transform(X))
        return np.einsum("ij,ij->i", R, R)
