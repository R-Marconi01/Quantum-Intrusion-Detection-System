"""E8 (opzionale) -- Clustering q-PCA + q-means, indice CH (Appendice E, Fig. E.8).

Proietta KDDCUP99 sulla prima componente principale (classica e quantistica)
e applica k-means / q-means al variare del numero di cluster n_k, confrontando
l'indice di Calinski-Harabasz. Le due curve dovrebbero risultare simili.

Uso:
    python -m experiments.e8_clustering
"""

import numpy as np
import pandas as pd

from qids.data import load_kddcup99
from qids.qsim import QPCA, q_means
from qids.utils import save_table, make_rng
from qids.utils.io import figure_path
from qids.utils.config import EXPERIMENTS


def calinski_harabasz(X, labels):
    from sklearn.metrics import calinski_harabasz_score
    if len(np.unique(labels)) < 2:
        return 0.0
    return float(calinski_harabasz_score(X, labels))


def main(make_plots: bool = True):
    cfg = EXPERIMENTS["E8_clustering"]
    print("=== E8 clustering q-PCA + q-means su KDDCUP99 ===")
    data = load_kddcup99()
    # usa l'intero test set proiettato in 1D (Appendice E)
    X = np.vstack([data["X_train"], data["X_test"]])
    rng = make_rng("E8")

    # PCA classica -> prima componente
    G = X.T @ X
    evals, evecs = np.linalg.eigh(G)
    v_classic = evecs[:, -1]
    Xc = (X @ v_classic).reshape(-1, 1)

    # QPCA -> prima componente (con errori)
    q = QPCA(p=cfg["p"], eps_theta=cfg["eps_theta"], eps=cfg["eps"],
             eta=cfg["eta"], delta=cfg["delta_pca"], rng=rng)
    q.fit(X)
    Xq = (X @ q.components_[0]).reshape(-1, 1)

    rows = []
    from sklearn.cluster import KMeans
    for nk in cfg["n_clusters_grid"]:
        km = KMeans(n_clusters=nk, n_init=3, random_state=0).fit(Xc)
        ch_c = calinski_harabasz(Xc, km.labels_)
        labels_q, _, _ = q_means(Xq, nk, delta=cfg["delta_qmeans"], rng=rng)
        ch_q = calinski_harabasz(Xq, labels_q)
        rows.append({"n_clusters": nk, "CH_classical": ch_c, "CH_quantum": ch_q})
        print(f"  n_k={nk:>3}: CH classico={ch_c:.3e}  quantistico={ch_q:.3e}")

    df = pd.DataFrame(rows)
    save_table(df, "e8_clustering_ch",
               caption="E8: indice CH per clustering classico vs quantistico (Fig. E.8).")
    if make_plots:
        _plot(df)
    return df


def _plot(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    a1.plot(df["n_clusters"], df["CH_classical"], "o-")
    a1.set_title("CH classico (PCA + k-means)")
    a1.set_xlabel("n_clusters"); a1.set_ylabel("CH")
    a2.plot(df["n_clusters"], df["CH_quantum"], "s-", color="tab:blue")
    a2.set_title("CH quantistico (q-PCA + q-means)")
    a2.set_xlabel("n_clusters")
    fig.tight_layout()
    fig.savefig(figure_path("e8_clustering_ch.pdf"))
    fig.savefig(figure_path("e8_clustering_ch.png"), dpi=120)
    print("[salvata] figura e8_clustering_ch.pdf/.png")


if __name__ == "__main__":
    main()
