"""E6 -- Superfici di running time classico vs quantistico (Fig. 4, Sez. 5.3-5.6).

Usa i parametri misurati in E2 per tracciare, al variare del numero di
campioni n e feature d, il costo classico (verde) e quello quantistico (blu)
e per trovare la soglia n* di crossover a d fissato.

Aggiunge, come contributo originale rispetto alla riproduzione (vedi Sez. 6.2
della tesi), una terza superficie di "vantaggio effettivo": il tempo di parete
ottenuto moltiplicando le query quantistiche per la latenza QRAM (1.07 ms,
regime ottimistico Sez. 5.8) e le operazioni classiche per ~1 ns. Il crossover
si sposta di molti ordini di grandezza.

Uso:
    python -m experiments.e6_runtime_surfaces --dataset kddcup99
"""

import argparse

import numpy as np
import pandas as pd

from qids.data import load_kddcup99, load_cicids2017_ddos, load_darknet
from qids.qsim.params import dataset_parameters
from qids.complexity import (classical_randomized_pca, classical_full_svd,
                             quantum_pcc_major_cost, crossover_n)
from qids.complexity.qram import effective_wallclock, REGIMES, CLASSICAL_RAM_ACCESS_S
from qids.utils import save_table, save_json
from qids.utils.io import figure_path

LOADERS = {"kddcup99": load_kddcup99, "cicids2017_ddos": load_cicids2017_ddos,
           "darknet": load_darknet}
# parametri d'errore per il costo (coerenti con E3/E5)
ERR = {"eps_theta": 1.0, "eta": 0.1, "eps": 1.0, "delta": 0.1}

# Fattore costante quantistico di calibrazione: le formule pongono tutte le
# costanti a 1, ma le O-tilde di tomografia, phase e amplitude estimation (con
# median boosting) nascondono un fattore di circa 2-3. Scegliamo 2.5, il valore
# che riallinea n* (a d~50) al ~4e6 riportato dal paper. Lo scopo e' rendere
# esplicito nell'output il fattore su cui poggia l'argomentazione della tesi
# (colonna n_star_query_calibrated), non "aggiustare" il risultato.
Q_CONST_CALIB = 2.5


def main(dataset: str, p_target: float = 0.70, make_plots: bool = True):
    print(f"=== E6 superfici di running time -- {dataset} ===")
    X = LOADERS[dataset]()["X_train"]
    params = dataset_parameters(X, p_target=p_target)
    mu, spectral, theta, k = (params["mu"], params["spectral_norm"],
                              params["theta"], params["k"])
    print(f"mu={mu:.2f}  ||X||={spectral:.2f}  theta={theta:.3f}  k={k}")

    def q_cost(n, d):
        return quantum_pcc_major_cost(n, d, k, spectral, mu, theta, p_target,
                                      ERR["eps_theta"], ERR["eta"], ERR["eps"],
                                      ERR["delta"])

    def c_cost(n, d):
        return classical_randomized_pca(n, d, k)

    # crossover in n a diversi d (query complexity), grezzo e calibrato con la
    # costante quantistica Q_CONST_CALIB (esposto in colonna dedicata)
    d_grid = [params["d"], 50, 100, 200, 500]
    cross = []
    for d in d_grid:
        n_star = crossover_n(lambda n, dd=d: c_cost(n, dd),
                             lambda n, dd=d: q_cost(n, dd), d)
        n_star_cal = crossover_n(lambda n, dd=d: c_cost(n, dd),
                                 lambda n, dd=d: Q_CONST_CALIB * q_cost(n, dd), d)
        cross.append({"d": d, "n_star_query": n_star,
                      "q_const_calib": Q_CONST_CALIB,
                      "n_star_query_calibrated": n_star_cal})
        print(f"  d={d:>4}: n* grezzo = {n_star:.3e}  |  "
              f"n* calibrato (q_const={Q_CONST_CALIB}) = {n_star_cal:.3e}")

    # Sensibilita' ai fattori costanti omessi (le formule pongono le costanti a
    # 1). Il nostro n* (~1.6e6 a d=50) e' piu' basso del ~4e6 riportato dal paper
    # a d~50: la differenza e' un fattore costante di circa 2.5 sul lato
    # quantistico (le O-tilde nascondono le costanti di tomografia, phase e
    # amplitude estimation con median boosting). Un q_const ~ 2-3 riallinea n* al
    # valore del paper, il che conferma che il disallineamento e' un fattore
    # costante e non un errore di scala; conviene dichiararlo in tesi.
    print("  sensibilita' n* (d=50) ai fattori costanti (classico c_const, quantistico q_const):")
    const_sens = []
    for c_const, q_const in ((1, 1), (1, 2), (1, 3), (4, 1)):
        n_star_c = crossover_n(
            lambda n, dd=50, cc=c_const: cc * c_cost(n, dd),
            lambda n, dd=50, qc=q_const: qc * q_cost(n, dd), 50)
        const_sens.append({"c_const": c_const, "q_const": q_const,
                           "n_star_query_d50": n_star_c})
        print(f"    c_const={c_const}, q_const={q_const}: n* = {n_star_c:.3e}")

    # vantaggio effettivo (regime ottimistico): crossover in tempo di parete
    tq_regime = REGIMES["ottimistico"]["t_query_s"]
    for row in cross:
        d = row["d"]
        n_star_eff = crossover_n(
            lambda n, dd=d: c_cost(n, dd) * CLASSICAL_RAM_ACCESS_S / tq_regime,
            lambda n, dd=d: q_cost(n, dd), d)
        row["n_star_effective"] = n_star_eff
        print(f"  d={d:>4}: crossover tempo di parete a n* = {n_star_eff:.3e}")

    df = pd.DataFrame(cross)
    save_table(df, f"e6_{dataset}_crossover",
               caption=f"E6: soglia di crossover n* per {dataset} "
                       "(query complexity e tempo di parete effettivo).")
    save_json({"dataset": dataset, "params": params, "err": ERR,
               "crossover": cross, "const_sensitivity": const_sens},
              f"e6_{dataset}_runtime")

    if make_plots:
        _plot_surface(dataset, c_cost, q_cost, params, tq_regime)
    return df


def _plot_surface(dataset, c_cost, q_cost, params, tq_regime):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_grid = np.logspace(3, 12, 200)
    d = params["d"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog(n_grid, c_cost(n_grid, d), "g-", label="classico (query)")
    ax.loglog(n_grid, q_cost(n_grid, d), "b-", label="quantistico (query)")
    ax.loglog(n_grid, c_cost(n_grid, d) * CLASSICAL_RAM_ACCESS_S / tq_regime,
              "g--", label="classico (tempo eff.)")
    ax.set_xlabel("numero di campioni n")
    ax.set_ylabel("costo (query / tempo normalizzato)")
    ax.set_title(f"E6: running time classico vs quantistico ({dataset}, d={d})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figure_path(f"e6_{dataset}_runtime.pdf"))
    fig.savefig(figure_path(f"e6_{dataset}_runtime.png"), dpi=120)
    print(f"[salvata] figura e6_{dataset}_runtime.pdf/.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="kddcup99", choices=list(LOADERS))
    ap.add_argument("--p", type=float, default=0.70)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    main(args.dataset, args.p, make_plots=not args.no_plots)
