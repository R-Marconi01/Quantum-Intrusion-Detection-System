"""Runner unico degli esperimenti.

Esegue in sequenza gli esperimenti che non richiedono dataset da scaricare a
mano (E1 in modalita' sintetica, E1b, E7) e, se i dataset sono presenti,
anche gli altri. Salta con un avviso quelli i cui dati mancano.

Uso:
    python -m experiments.run_all              # solo esperimenti sempre eseguibili
    python -m experiments.run_all --all        # tutti (richiede i dataset)
    python -m experiments.run_all --only E1 E7
"""

import argparse
import traceback


def _safe(name, fn):
    print(f"\n{'='*60}\n{name}\n{'='*60}")
    try:
        fn()
        return True
    except FileNotFoundError as e:
        print(f"[SALTATO] {name}: dataset mancante -> {e}")
    except Exception as e:  # non interrompere la sequenza
        print(f"[ERRORE] {name}: {e}")
        traceback.print_exc()
    return False


def main(run_all: bool, only=None):
    from experiments import (e1_tomography, e1b_heuristic_scaling,
                             e7_qram_resources)

    tasks = {
        "E1": lambda: e1_tomography.main(synthetic=not run_all, repeats=100,
                                         make_plots=True),
        "E1b": lambda: e1b_heuristic_scaling.main(),
        "E7": lambda: e7_qram_resources.main(),
    }
    if run_all:
        from experiments import (e0_baseline, e2_dataset_params, e3_pcc_kdd,
                                 e4_ensemble_cicids, e5_reconstruction,
                                 e6_runtime_surfaces, e8_clustering)
        tasks.update({
            "E0": lambda: e0_baseline.main("kddcup99"),
            "E2": lambda: e2_dataset_params.main("kddcup99"),
            "E3": lambda: e3_pcc_kdd.run(minor=False),
            "E3b": lambda: e3_pcc_kdd.run(minor=True),
            "E4": lambda: e4_ensemble_cicids.run(),
            "E5": lambda: e5_reconstruction.run("cicids"),
            "E6": lambda: e5_reconstruction.run("darknet"),
            "E6surf": lambda: e6_runtime_surfaces.main("kddcup99"),
            "E8": lambda: e8_clustering.main(),
        })

    selected = only if only else list(tasks)
    results = {name: _safe(name, tasks[name]) for name in selected if name in tasks}
    print(f"\n{'='*60}\nRiepilogo: "
          + ", ".join(f"{k}={'OK' if v else 'skip/err'}" for k, v in results.items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="esegue tutti gli esperimenti")
    ap.add_argument("--only", nargs="+", default=None, help="es.: --only E1 E7")
    args = ap.parse_args()
    main(args.all, args.only)
