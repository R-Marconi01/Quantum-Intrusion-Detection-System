"""E0 -- Preprocessing e baseline classica (sanity check).

Carica un dataset, addestra una PCA classica e ne riporta i parametri di
runtime (mu(X), norma spettrale, sigma_min, condizionamento, k per il target
di varianza). Verifica che la pipeline dati -> PCA -> PCC/reconstruction
giri end-to-end prima di iniettare gli errori quantistici.

Uso:
    python -m experiments.e0_baseline --dataset kddcup99
"""

import argparse

import numpy as np
import pandas as pd

from qids.data import load_kddcup99, load_cicids2017_ddos, load_darknet
from qids.qsim.params import dataset_parameters
from qids.models import PCC, ReconstructionLossDetector, binary_metrics
from qids.utils import save_table, save_json

LOADERS = {
    "kddcup99": lambda: load_kddcup99(),
    "cicids2017_ddos": lambda: load_cicids2017_ddos(),
    "darknet": lambda: load_darknet(),
}


def classical_pca(X, p_target):
    """PCA classica: restituisce (components, eigenvalues, k)."""
    G = X.T @ X
    evals, evecs = np.linalg.eigh(G)
    order = np.argsort(evals)[::-1]
    evals = np.clip(evals[order], 0, None)
    evecs = evecs[:, order]
    ratios = np.cumsum(evals) / evals.sum()
    k = int(np.searchsorted(ratios, p_target) + 1)
    lam = evals[:k] / (X.shape[0] - 1)      # autovalori della covarianza
    return evecs[:, :k].T, lam, k


def main(dataset: str, p_target: float = 0.70):
    print(f"=== E0 baseline su {dataset} ===")
    data = LOADERS[dataset]()
    X_train = data["X_train"]
    print(f"train: {X_train.shape}, test: {data['X_test'].shape}")

    params = dataset_parameters(X_train, p_target=p_target)
    print("\nParametri di runtime (Tabella 2):")
    for k, v in params.items():
        print(f"  {k:22s}: {v}")

    comps, lam, k = classical_pca(X_train, p_target)
    print(f"\nPCA classica: {k} componenti per p={p_target}")

    # sanity check PCC major-only
    pcc = PCC(comps, lam).calibrate(X_train, alpha=0.05)
    pred = pcc.predict(data["X_test"])
    m = binary_metrics(data["y_test"], pred)
    print(f"PCC major-only (alpha=0.05): "
          f"F1={m['f1']:.2f}%  acc={m['accuracy']:.2f}%")

    # sanity check reconstruction loss
    rec = ReconstructionLossDetector(comps)
    s = rec.scores(data["X_test"])
    rec.threshold = float(np.quantile(rec.scores(X_train), 0.95))
    mr = binary_metrics(data["y_test"], rec.predict(data["X_test"]))
    print(f"Reconstruction loss (t=q95 train): "
          f"F1={mr['f1']:.2f}%  acc={mr['accuracy']:.2f}%")

    save_json({"dataset": dataset, "params": params,
               "pcc": m, "reconstruction": mr}, f"e0_{dataset}")
    df = pd.DataFrame([params])
    save_table(df, f"e0_{dataset}_params",
               caption=f"Parametri di runtime del dataset {dataset} (E0).")
    return params


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="kddcup99", choices=list(LOADERS))
    ap.add_argument("--p", type=float, default=0.70)
    args = ap.parse_args()
    main(args.dataset, args.p)
