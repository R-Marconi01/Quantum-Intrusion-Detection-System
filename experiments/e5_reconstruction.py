"""E5 / E6 -- Reconstruction loss, sweep su delta (Tabelle 5 e 6).

Riproduce il confronto classico (c) vs quantistico (q) del rilevatore a
reconstruction loss, al variare dell'errore delta sulle componenti, su
CIC-IDS2017 (Sez. 5.5) o DARKNET (Sez. 5.6). All'aumentare di delta il
modello tende a classificare tutto come attacco (recall su, precision giu').

Include la verifica dell'incoerenza segnalata nel paper per CIC-IDS2017
(12 componenti @ 94.88% vs 32 componenti @ 99.75%): stampa quante componenti
servono per ciascun target e con quali si riproduce la Tabella 5.

Uso:
    python -m experiments.e5_reconstruction --dataset cicids   # Tabella 5
    python -m experiments.e5_reconstruction --dataset darknet  # Tabella 6
"""

import argparse

import numpy as np
import pandas as pd

from qids.data import load_cicids2017_full, load_darknet
from qids.models import ReconstructionLossDetector, binary_metrics
from qids.qsim import QPCA
from qids.utils import save_table, save_json, make_rng
from .common import classical_pca_full


def _separability_diag(detector, Xval, yval, tag=""):
    """Stampa la separabilita' degli score SSE tra normali e anomalie sul
    validation. Se le medie sono quasi uguali, il problema e' nei dati/label
    (o nel numero di componenti), non nella soglia."""
    s = detector.scores(Xval)
    yval = np.asarray(yval).astype(bool)
    m0, m1 = float(s[~yval].mean()), float(s[yval].mean())
    sep = (m1 - m0) / (float(s.std()) + 1e-12)
    print(f"  [diag {tag}] SSE medio normali={m0:.3g} anomalie={m1:.3g} "
          f"(separazione={sep:.2f} std); anomalie nel val={100*yval.mean():.1f}%")
    if sep < 0.2:
        print("  [ATTENZIONE] separazione quasi nulla: verifica label/feature "
              "del dataset (la soglia degenererebbe a 'flag di tutto').")


def _classical_components(sigma, Vt, n_target=None, p_target=None):
    if n_target is not None:
        return Vt[:n_target], n_target
    ratios = np.cumsum(sigma**2) / np.sum(sigma**2)
    k = int(np.searchsorted(ratios, p_target) + 1)
    return Vt[:k], k


def run(dataset: str, repeats: int = 1):
    if dataset == "cicids":
        from qids.utils.config import EXPERIMENTS
        cfg = EXPERIMENTS["E5_cicids_reconstruction"]
        data = load_cicids2017_full(n_train=cfg["n_train"],
                                    n_quantiles=cfg["n_quantiles"])
        n_components = cfg["n_components_hint"]
        threshold = cfg["threshold"]
    else:
        from qids.utils.config import EXPERIMENTS
        cfg = EXPERIMENTS["E6_darknet_reconstruction"]
        data = load_darknet(n_train=cfg["n_train"])
        n_components = None
        threshold = cfg["threshold"]

    Xtr = data["X_train"]
    Xval, yval = data["X_val"], data["y_val"]
    Xte, yte = data["X_test"], data["y_test"]

    sigma, Vt, _ = classical_pca_full(Xtr)
    ratios = np.cumsum(sigma**2) / np.sum(sigma**2)

    # --- verifica incoerenza numero componenti / varianza (per la tesi)
    diag = {}
    for p in (0.9488, 0.9965, 0.9975):
        k = int(np.searchsorted(ratios, p) + 1)
        diag[f"k_for_p={p}"] = k
    for k in (12, 32, 34, 35):
        if k <= len(ratios):
            diag[f"p_for_k={k}"] = float(ratios[k - 1])
    print("Diagnostica componenti/varianza:")
    for k, v in diag.items():
        print(f"  {k}: {v}")
    save_json({"dataset": dataset, "diagnostics": diag}, f"e5_{dataset}_component_diag")

    # modello classico: fissa il numero di componenti come nel paper
    if n_components is None:
        comps_c, kc = _classical_components(sigma, Vt, p_target=cfg["p"])
    else:
        comps_c, kc = _classical_components(sigma, Vt, n_target=n_components)
    print(f"\nModello classico: {kc} componenti "
          f"(varianza {ratios[kc-1]*100:.2f}%)")

    rec_c = ReconstructionLossDetector(comps_c, threshold=threshold)
    # soglia classica tarata sull'F1 di validation (come nel paper)
    t_opt, f1_opt = rec_c.tune_threshold(Xval, yval)
    print(f"soglia classica t = {t_opt:.4f} (F1_val={f1_opt:.2f}); paper t={threshold}")
    _separability_diag(rec_c, Xval, yval, "classico")
    mc = binary_metrics(yte, rec_c.predict(Xte))

    theta_kc = float((sigma[kc - 1] + (sigma[kc] if kc < len(sigma) else 0)) / 2)
    delta_ref = min(cfg["delta_grid"])   # delta di riferimento (working point)

    def fit_quantum(delta, run):
        rng = make_rng("E5_" + dataset, run=run)
        q = QPCA(p=None, eps_theta=cfg["eps_theta"], eps=cfg["eps"],
                 delta=delta, eta=cfg["eta"], theta=theta_kc,
                 sample_factor=cfg["sample_factor"], rng=rng)
        return q.fit(Xtr)

    # La soglia quantistica viene tarata una sola volta sui propri score di
    # validation, al delta di riferimento (il working point in cui q eguaglia c),
    # e poi tenuta fissa lungo tutto lo sweep di delta. Cosi' il degrado al
    # crescere di delta emerge davvero (recall su, precision giu'), mentre
    # riusare la soglia del modello classico, che vive su una scala diversa,
    # farebbe collassare il modello sul "segnala tutto".
    q_ref = fit_quantum(delta_ref, run=0)
    rec_q_ref = ReconstructionLossDetector(q_ref.components_)
    t_q, f1_q = rec_q_ref.tune_threshold(Xval, yval)
    print(f"soglia quantistica congelata t_q = {t_q:.4f} "
          f"(F1_val={f1_q:.2f}) al delta di riferimento={delta_ref}")

    rows = []
    for delta in cfg["delta_grid"]:
        mq_runs = []
        for r in range(repeats):
            q = fit_quantum(delta, run=r)
            rec_q = ReconstructionLossDetector(q.components_, threshold=t_q)
            mq_runs.append(binary_metrics(yte, rec_q.predict(Xte)))
        mq = {k: np.mean([m[k] for m in mq_runs]) for k in mq_runs[0]}
        rows.append({"delta": delta,
                     "recall_q": mq["recall"], "recall_c": mc["recall"],
                     "precision_q": mq["precision"], "precision_c": mc["precision"],
                     "f1_q": mq["f1"], "f1_c": mc["f1"],
                     "accuracy_q": mq["accuracy"], "accuracy_c": mc["accuracy"]})
        print(f"delta={delta:>4}: F1 q={mq['f1']:.2f}  c={mc['f1']:.2f}  "
              f"recall_q={mq['recall']:.2f}  prec_q={mq['precision']:.2f}")

    df = pd.DataFrame(rows).round(2)
    name = "e5_cicids_reconstruction" if dataset == "cicids" else "e6_darknet_reconstruction"
    cap = ("E5: reconstruction loss su CIC-IDS2017 (Tab. 5)." if dataset == "cicids"
           else "E6: reconstruction loss su DARKNET (Tab. 6).")
    save_table(df, name, caption=cap)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cicids", choices=["cicids", "darknet"])
    ap.add_argument("--repeats", type=int, default=1)
    args = ap.parse_args()
    run(args.dataset, args.repeats)
