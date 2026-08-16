"""E4 -- PCC vs Ensemble PCC su CIC-IDS2017 (DDoS) (Tabella 4, Sez. 5.4).

Confronta QPCA70 con PCC major+minor (colonna q1) e con Ensemble PCC
(colonna q2), al variare di alpha. L'ensemble usa sei criteri (dot, coseno,
correlazione su major e minor) e migliora recall/accuracy rispetto al PCC.

Uso:
    python -m experiments.e4_ensemble_cicids [--repeats N]
"""

import argparse

import numpy as np
import pandas as pd

from qids.data import load_cicids2017_ddos
from qids.models import PCC, EnsemblePCC, binary_metrics
from qids.utils import save_table, make_rng
from qids.utils.config import EXPERIMENTS
from .common import quantum_pca_model


def run(repeats: int = 1):
    cfg = EXPERIMENTS["E4_cicids_ensemble"]
    data = load_cicids2017_ddos(n_train=cfg["n_train"])
    Xtr, Xte, yte = data["X_train"], data["X_test"], data["y_test"]
    theta_min = cfg["theta_min"]

    rows = []
    for alpha in cfg["alpha_grid"]:
        pcc_runs, ens_runs = [], []
        for r in range(repeats):
            rng = make_rng("E4", run=r)
            qm = quantum_pca_model(Xtr, cfg, rng, theta_min=theta_min)
            args = (qm["components"], qm["eigenvalues"],
                    qm.get("minor_components"), qm.get("minor_eigenvalues"))
            pcc = PCC(*args).calibrate(Xtr, alpha)
            ens = EnsemblePCC(*args).calibrate(Xtr, alpha)
            pcc_runs.append(binary_metrics(yte, pcc.predict(Xte)))
            ens_runs.append(binary_metrics(yte, ens.predict(Xte)))
        q1 = {k: np.mean([m[k] for m in pcc_runs]) for k in pcc_runs[0]}
        q2 = {k: np.mean([m[k] for m in ens_runs]) for k in ens_runs[0]}
        rows.append({"alpha_%": alpha * 100,
                     "recall_q1": q1["recall"], "recall_q2": q2["recall"],
                     "precision_q1": q1["precision"], "precision_q2": q2["precision"],
                     "f1_q1": q1["f1"], "f1_q2": q2["f1"],
                     "accuracy_q1": q1["accuracy"], "accuracy_q2": q2["accuracy"]})
        print(f"alpha={alpha*100:>4.0f}%  F1 PCC={q1['f1']:.2f}  Ensemble={q2['f1']:.2f}")

    df = pd.DataFrame(rows).round(2)
    save_table(df, "e4_cicids_ensemble",
               caption="E4: QPCA70 PCC (q1) vs Ensemble (q2) su CIC-IDS2017 (Tab. 4).")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=1)
    args = ap.parse_args()
    run(args.repeats)
