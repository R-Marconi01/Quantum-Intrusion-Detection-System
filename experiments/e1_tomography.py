"""E1 -- Tomografia: bound teorico vs simulazione (Appendice C, Fig. C.6/C.7).

Due analisi sulla prima componente principale di CIC-MalMem-2022 (d=55):

1. Curva N (numero di misure) vs errore l2 di ricostruzione, confrontata con
   il bound teorico N = 36 d log d / delta^2 (Figura C.6). Mostra che si
   raggiunge l'errore target 0.03 con ~10^4 misure invece di ~10^7.

2. Distribuzione dell'errore l2 su n_repeats ripetizioni con un numero fisso
   di misure (Figura C.7): l'errore e' centrato intorno al target.

Se CIC-MalMem-2022 non e' disponibile, l'esperimento ripiega su un vettore
sintetico di dimensione d=55, cosi' da restare eseguibile ovunque.

Uso:
    python -m experiments.e1_tomography [--synthetic] [--repeats 1000]
"""

import argparse

import numpy as np
import pandas as pd

from qids.qsim.tomography import tomography_l2, n_measurements_l2
from qids.utils import save_table, save_json, make_rng
from qids.utils.io import figure_path
from qids.utils.config import EXPERIMENTS


def _load_vector(synthetic: bool):
    if not synthetic:
        try:
            from qids.data import load_malmem_first_pc
            v, d = load_malmem_first_pc()
            return v, d, "CIC-MalMem-2022 (prima PC)"
        except FileNotFoundError as e:
            print(f"[avviso] {e}\n  -> uso un vettore sintetico d=55.")
    rng = np.random.default_rng(0)
    v = rng.exponential(size=55)   # spettro non uniforme, realistico
    v = v / np.linalg.norm(v)
    return v, 55, "sintetico (d=55)"


def curve_N_vs_error(v, delta_target, rng, n_points=40):
    """Errore l2 medio in funzione del numero di misure (curva simulata)."""
    d = v.size
    N_theory = n_measurements_l2(d, delta_target)
    grid = np.unique(np.geomspace(10, N_theory, n_points).astype(int))
    errs = []
    for N in grid:
        # media su alcune ripetizioni per stabilizzare la curva
        e = [np.linalg.norm(tomography_l2(v, delta_target, rng, n_measurements=int(N)) - v)
             for _ in range(5)]
        errs.append(np.mean(e))
    return grid, np.array(errs), N_theory


def error_distribution(v, n_meas, n_repeats, delta_target, rng):
    return np.array([
        np.linalg.norm(tomography_l2(v, delta_target, rng, n_measurements=int(n_meas)) - v)
        for _ in range(n_repeats)])


def main(synthetic=False, repeats=None, make_plots=True):
    cfg = EXPERIMENTS["E1_tomography"]
    delta = cfg["delta_target"]
    repeats = repeats or cfg["n_repeats"]
    v, d, source = _load_vector(synthetic)
    print(f"=== E1 tomografia -- vettore: {source}, d={d}, delta target={delta} ===")
    rng = make_rng("E1_tomography")

    grid, errs, N_theory = curve_N_vs_error(v, delta, rng)
    # numero di misure empirico per raggiungere il target
    reached = grid[errs <= delta]
    N_emp = int(reached[0]) if reached.size else int(grid[-1])
    saving = N_theory / max(N_emp, 1)
    print(f"N teorico (36 d log d / delta^2) = {N_theory:.3e}")
    print(f"N empirico per errore <= {delta}  = {N_emp:.3e}")
    print(f"fattore di risparmio ~ {saving:.1f}x")

    df_curve = pd.DataFrame({"n_measurements": grid, "l2_error": errs})
    save_table(df_curve, "e1_curve_N_vs_error",
               caption="E1: errore l2 della tomografia vs numero di misure.")

    n_hist = cfg["n_meas_hist"] if not synthetic else N_emp
    dist = error_distribution(v, n_hist, repeats, delta, rng)
    stats = {"n_measurements": int(n_hist), "repeats": repeats,
             "mean_error": float(dist.mean()), "std_error": float(dist.std()),
             "median_error": float(np.median(dist)),
             "frac_within_target": float(np.mean(dist <= delta)),
             "N_theory": N_theory, "N_empirical": N_emp, "saving_factor": saving,
             "source": source, "d": d}
    # rapporto di sotto-campionamento rispetto al bound teorico per delta
    reduction = N_theory / max(n_hist, 1)
    stats["reduction_vs_theory"] = float(reduction)
    save_json(stats, "e1_tomography_stats")
    # Attenzione a come si formula la didascalia: non e' vero che "la tomografia
    # rispetta il bound nell'X% dei run" (il bound e' garantito al numero di
    # misure teorico), ma piuttosto che "con N ridotto di ~R volte l'errore
    # resta sotto il target nell'X% dei run".
    print(f"\nDistribuzione errore ({repeats} run, {n_hist} misure, "
          f"N ridotto di ~{reduction:.0f}x rispetto al bound teorico): "
          f"media={dist.mean():.4f}  std={dist.std():.4f}")
    print(f"  -> con questo N ridotto, l'errore l2 resta sotto il target "
          f"({delta}) nel {100*stats['frac_within_target']:.1f}% dei run "
          f"(il bound del Teorema B.4 e' garantito solo a N={N_theory:.2e}).")

    if make_plots:
        _plots(grid, errs, N_theory, delta, dist, d)
    return stats


def _plots(grid, errs, N_theory, delta, dist, d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    theory = np.sqrt(36 * d * np.log(d) / grid)  # delta implicito dal bound
    ax.loglog(grid, theory, label="bound teorico", lw=2)
    ax.loglog(grid, errs, "o-", label="simulazione", ms=3)
    ax.axhline(delta, ls="--", c="gray", label=f"target l2 = {delta}")
    ax.axvline(N_theory, ls=":", c="red", label="N teorico")
    ax.set_xlabel("numero di misure N")
    ax.set_ylabel("errore l2")
    ax.set_title("E1: tomografia, bound teorico vs simulazione")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figure_path("e1_curve_N_vs_error.pdf"))
    fig.savefig(figure_path("e1_curve_N_vs_error.png"), dpi=120)

    fig2, ax2 = plt.subplots(figsize=(6, 4))
    ax2.hist(dist, bins=40, density=True, alpha=0.7)
    ax2.axvline(delta, ls="--", c="red", label=f"target = {delta}")
    ax2.axvline(dist.mean(), ls="-", c="k", label=f"media = {dist.mean():.3f}")
    ax2.set_xlabel("errore l2")
    ax2.set_ylabel("densita'")
    ax2.set_title("E1: distribuzione dell'errore di tomografia")
    ax2.legend(fontsize=8)
    fig2.tight_layout()
    fig2.savefig(figure_path("e1_error_distribution.pdf"))
    fig2.savefig(figure_path("e1_error_distribution.png"), dpi=120)
    print("[salvate] figure e1_*.pdf/.png in results/figures/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true",
                    help="usa un vettore sintetico invece di CIC-MalMem-2022")
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    main(args.synthetic, args.repeats, make_plots=not args.no_plots)
