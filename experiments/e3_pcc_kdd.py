"""E3 / E3b -- PCC su KDDCUP99, classico vs quantistico (Tabelle 3 e C.7).

Riproduce il confronto PCA70 (c) vs QPCA70 (q) al variare del false alarm
rate alpha. Con ``--minor`` include anche le componenti minori (theta_min =
sqrt(0.20)), riproducendo la Tabella C.7.

Per alimentare la discussione critica della tesi (Sez. 6), ogni riga puo'
essere ripetuta su piu' seed (``--repeats``) riportando media +- deviazione
standard delle metriche quantistiche.

Uso:
    python -m experiments.e3_pcc_kdd                # Tabella 3 (major only)
    python -m experiments.e3_pcc_kdd --minor        # Tabella C.7
    python -m experiments.e3_pcc_kdd --repeats 20   # con varianza fra run
"""

import argparse

import numpy as np
import pandas as pd

from qids.data import load_kddcup99
from qids.models import PCC, binary_metrics
from qids.utils import save_table, make_rng
from qids.utils.config import EXPERIMENTS
from .common import classical_pca_model, quantum_pca_model


def run(minor: bool, repeats: int = 1):
    cfg = EXPERIMENTS["E3b_kdd_pcc_major_minor" if minor else "E3_kdd_pcc_major"]
    data = load_kddcup99(n_train=cfg["n_train"])
    Xtr, Xte, yte = data["X_train"], data["X_test"], data["y_test"]
    theta_min = cfg.get("theta_min") if minor else None

    # modello classico (una volta sola: deterministico)
    cm = classical_pca_model(Xtr, cfg["p"], theta_min=theta_min)
    print(f"PCA classica: k={cm['k']} major"
          + (f", q={cm.get('q')} minor" if minor else ""))

    rows = []
    for alpha in cfg["alpha_grid"]:
        pcc_c = PCC(cm["components"], cm["eigenvalues"],
                    cm.get("minor_components"), cm.get("minor_eigenvalues"))
        pcc_c.calibrate(Xtr, alpha)
        mc = binary_metrics(yte, pcc_c.predict(Xte))

        # modello quantistico, eventualmente ripetuto su piu' seed
        mq_runs = []
        for r in range(repeats):
            rng = make_rng("E3" + ("b" if minor else ""), run=r)
            qm = quantum_pca_model(Xtr, cfg, rng, theta_min=theta_min)
            pcc_q = PCC(qm["components"], qm["eigenvalues"],
                        qm.get("minor_components"), qm.get("minor_eigenvalues"))
            pcc_q.calibrate(Xtr, alpha)
            mq_runs.append(binary_metrics(yte, pcc_q.predict(Xte)))
        mq = {k: np.mean([m[k] for m in mq_runs]) for k in mq_runs[0]}
        mq_std = {k: np.std([m[k] for m in mq_runs]) for k in mq_runs[0]}

        row = {"alpha_%": alpha * 100,
               "recall_c": mc["recall"], "recall_q": mq["recall"],
               "precision_c": mc["precision"], "precision_q": mq["precision"],
               "f1_c": mc["f1"], "f1_q": mq["f1"],
               "accuracy_c": mc["accuracy"], "accuracy_q": mq["accuracy"]}
        if repeats > 1:
            row.update({"f1_q_std": mq_std["f1"], "recall_q_std": mq_std["recall"]})
        rows.append(row)
        print(f"alpha={alpha*100:>4.0f}%  F1 c={mc['f1']:.2f}  q={mq['f1']:.2f}"
              + (f" +-{mq_std['f1']:.2f}" if repeats > 1 else ""))

    df = pd.DataFrame(rows).round(2)
    name = "e3b_kdd_pcc_major_minor" if minor else "e3_kdd_pcc_major"
    cap = ("E3b: PCC major+minor su KDDCUP99 (cfr. Tabella C.7)." if minor
           else "E3: PCC major-only su KDDCUP99 (cfr. Tabella 3).")
    save_table(df, name, caption=cap)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--minor", action="store_true", help="include componenti minori (Tab. C.7)")
    ap.add_argument("--repeats", type=int, default=1, help="run per media +- std")
    args = ap.parse_args()
    run(args.minor, args.repeats)
