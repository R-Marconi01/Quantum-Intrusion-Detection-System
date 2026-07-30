"""E2 -- Parametri di runtime dei dataset (Step 2 del framework, Tabella 2).

Misura mu(X), la norma spettrale, sigma_min, il condizionamento effettivo e,
per una griglia di target di varianza p, il numero di componenti k e la soglia
theta, cioe' i parametri da cui dipendono i tempi di esecuzione quantistici.

Uso:
    python -m experiments.e2_dataset_params --dataset kddcup99
"""

import argparse

import numpy as np
import pandas as pd

from qids.data import load_kddcup99, load_cicids2017_ddos, load_darknet
from qids.qsim.params import dataset_parameters, best_mu
from qids.utils import save_table, save_json

LOADERS = {
    "kddcup99": load_kddcup99,
    "cicids2017_ddos": load_cicids2017_ddos,
    "darknet": load_darknet,
}


def main(dataset: str, p_grid=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)):
    print(f"=== E2 parametri di runtime -- {dataset} ===")
    X = LOADERS[dataset]()["X_train"]

    rows = [dataset_parameters(X, p_target=p) for p in p_grid]
    df = pd.DataFrame(rows)
    save_table(df, f"e2_{dataset}_params_by_p",
               caption=f"E2: parametri di runtime di {dataset} al variare di p.")
    print(df.to_string(index=False))

    # profilo di mu(X) al variare del parametro p della Def. B.3
    mu_min, mu_kind, mu_all = best_mu(X)
    save_json({"dataset": dataset, "mu_min": mu_min, "mu_choice": mu_kind,
               "mu_profile": mu_all}, f"e2_{dataset}_mu_profile")
    print(f"\nmu(X) minimo = {mu_min:.3f} ({mu_kind}); "
          f"Frobenius = {mu_all['Frobenius']:.3f}")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="kddcup99", choices=list(LOADERS))
    args = ap.parse_args()
    main(args.dataset)
