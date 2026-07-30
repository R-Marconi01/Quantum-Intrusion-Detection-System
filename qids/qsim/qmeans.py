"""q-means simulato (Teorema B.10, Kerenidis et al.).

Il q-means e' un k-means in cui (i) le distanze punto-centroide sono stimate
con errore epsilon (Teorema B.7, amplitude estimation) e (ii) i centroidi
aggiornati sono letti con tomografia, quindi noti a meno di errore delta in
norma l2. Il teorema garantisce centroidi delta-vicini a quelli classici.

Per rendere trattabile la simulazione su centinaia di migliaia di punti, il
rumore di amplitude estimation sulle distanze e' modellato come rumore
uniforme troncato in [-eps, +eps] (vettorizzato) invece di campionare la
distribuzione esatta per ogni coppia punto-centroide; i centroidi sono
perturbati con rumore sferico di norma <= delta.
"""

import numpy as np

__all__ = ["q_means"]


def _perturb_centroids(C, delta, rng):
    """Perturba ogni centroide con un vettore uniforme nella palla l2 di
    raggio delta (modello del rumore di tomografia sul centroide)."""
    if delta == 0:
        return C
    noise = rng.normal(size=C.shape)
    norms = np.linalg.norm(noise, axis=1, keepdims=True)
    radii = delta * rng.uniform(0, 1, size=(C.shape[0], 1)) ** (1.0 / C.shape[1])
    return C + noise / np.maximum(norms, 1e-30) * radii


def _kmeans_pp_init(X, n_clusters, rng):
    """Inizializzazione k-means++ (la scelta dei centroidi iniziali non fa
    parte dell'errore quantistico, quindi si usa la stessa del k-means
    classico per un confronto equo)."""
    n = X.shape[0]
    centers = [X[rng.integers(n)]]
    closest = np.sum((X - centers[0]) ** 2, axis=1)
    for _ in range(1, n_clusters):
        probs = closest / closest.sum()
        idx = rng.choice(n, p=probs)
        centers.append(X[idx])
        closest = np.minimum(closest, np.sum((X - centers[-1]) ** 2, axis=1))
    return np.array(centers)


def q_means(X, n_clusters: int, delta: float, rng: np.random.Generator,
            eps_dist: float | None = None, max_iter: int = 100,
            tol: float = 1e-4, chunk: int = 200_000):
    """Esegue q-means su X (n, d). Restituisce (labels, centroids, n_iter).

    Parameters
    ----------
    delta : errore l2 sui centroidi (tomografia), es. 0.0005 in Appendice E.
    eps_dist : errore sulle distanze al quadrato; se None usa delta.
    chunk : dimensione dei blocchi per il calcolo delle distanze (memoria).
    """
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    n, d = X.shape
    if eps_dist is None:
        eps_dist = delta
    C = _kmeans_pp_init(X, n_clusters, rng)
    labels = np.zeros(n, dtype=int)
    for it in range(max_iter):
        # assegnazione con distanze rumorose (Teorema B.7)
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            d2 = ((X[start:stop, None, :] - C[None, :, :]) ** 2).sum(axis=2)
            if eps_dist > 0:
                d2 = d2 + rng.uniform(-eps_dist, eps_dist, size=d2.shape)
            labels[start:stop] = np.argmin(d2, axis=1)
        # aggiornamento centroidi + rumore di tomografia (Teorema B.10)
        C_new = np.empty_like(C)
        for j in range(n_clusters):
            members = X[labels == j]
            C_new[j] = members.mean(axis=0) if len(members) else X[rng.integers(n)]
        C_new = _perturb_centroids(C_new, delta, rng)
        shift = float(np.linalg.norm(C_new - C))
        C = C_new
        if shift <= tol:
            break
    return labels, C, it + 1
