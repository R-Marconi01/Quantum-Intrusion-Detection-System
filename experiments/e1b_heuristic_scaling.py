"""E1b (contributo originale) -- Generalizzazione dell'euristica di risparmio
campioni della tomografia (Appendice C / Sez. 5.6).

Il paper ricava un fattore di risparmio ~100-1000 su un solo caso (d=55,
delta=0.03) e lo riusa su DARKNET. Qui misuriamo il fattore empirico C tale
che N_emp ~ C * d log d / delta^2 al variare di d e delta, per verificare se
l'euristica sia trasferibile o se C dipenda da delta/d. Se C dipende da delta,
il risultato della Sez. 5.6 va ridimensionato (materiale per la Sez. 6.1).

Uso:
    python -m experiments.e1b_heuristic_scaling
"""

import numpy as np
import pandas as pd

from qids.qsim.tomography import tomography_l2, n_measurements_l2
from qids.utils import save_table, make_rng
from qids.utils.io import figure_path


def empirical_N(v, delta, rng, trials=5, n_points=30):
    """Minimo N per cui l'errore l2 medio scende sotto delta."""
    d = v.size
    N_theory = n_measurements_l2(d, delta)
    grid = np.unique(np.geomspace(10, N_theory, n_points).astype(int))
    for N in grid:
        errs = [np.linalg.norm(tomography_l2(v, delta, rng, n_measurements=int(N)) - v)
                for _ in range(trials)]
        if np.mean(errs) <= delta:
            return int(N), N_theory
    return int(grid[-1]), N_theory


def synthetic_pc(d, rng):
    """Vettore realistico: spettro esponenziale, normalizzato."""
    v = rng.exponential(size=d)
    return v / np.linalg.norm(v)


def main():
    print("=== E1b generalizzazione euristica tomografia ===")
    rng = make_rng("E1b")
    d_grid = [20, 55, 85, 120]
    delta_grid = [0.3, 0.1, 0.03, 0.01]
    rows = []
    for d in d_grid:
        v = synthetic_pc(d, rng)
        for delta in delta_grid:
            N_emp, N_theory = empirical_N(v, delta, rng)
            base = d * np.log(d) / delta**2
            C_emp = N_emp / base
            saving = N_theory / N_emp
            rows.append({"d": d, "delta": delta, "N_theory": N_theory,
                         "N_empirical": N_emp, "C_empirical": C_emp,
                         "saving_factor": saving})
            print(f"  d={d:>3} delta={delta:<5}: N_teo={N_theory:.2e} "
                  f"N_emp={N_emp:.2e}  C={C_emp:.3f}  risparmio={saving:.0f}x")

    df = pd.DataFrame(rows)
    save_table(df, "e1b_heuristic_scaling",
               caption="E1b: fattore empirico C e risparmio della tomografia "
                       "al variare di d e delta.")
    # verifica dipendenza di C da delta
    print("\nDipendenza di C da delta (media su d):")
    print(df.groupby("delta")["C_empirical"].mean().to_string())
    _plot(df)
    return df


def _plot(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    for d in sorted(df["d"].unique()):
        sub = df[df["d"] == d]
        ax.plot(sub["delta"], sub["saving_factor"], "o-", label=f"d={d}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("delta"); ax.set_ylabel("fattore di risparmio N_teo/N_emp")
    ax.set_title("E1b: risparmio campioni della tomografia")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figure_path("e1b_heuristic_scaling.pdf"))
    fig.savefig(figure_path("e1b_heuristic_scaling.png"), dpi=120)
    print("[salvata] figura e1b_heuristic_scaling.pdf/.png")


if __name__ == "__main__":
    main()
