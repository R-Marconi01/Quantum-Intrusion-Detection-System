"""Runner unico degli esperimenti.

Esegue in sequenza gli esperimenti che non richiedono dataset da scaricare a
mano (E1 in modalita' sintetica) e, se i dataset sono presenti, anche gli
altri. Salta con un avviso quelli i cui dati mancano, senza interrompere la
sequenza.

Uso:
    python -m experiments.run_all              # solo esperimenti sempre eseguibili
    python -m experiments.run_all --all        # tutti (KDDCUP99 e' automatico)
    python -m experiments.run_all --only E1 E3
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
    from experiments import e1_tomography

    tasks = {
        "E1": lambda: e1_tomography.main(synthetic=not run_all, repeats=100,
                                         make_plots=True),
    }
    if run_all:
        from experiments import e0_baseline, e2_dataset_params, e3_pcc_kdd
        tasks.update({
            "E0": lambda: e0_baseline.main("kddcup99"),
            "E2": lambda: e2_dataset_params.main("kddcup99"),
            "E3": lambda: e3_pcc_kdd.run(minor=False),
            "E3b": lambda: e3_pcc_kdd.run(minor=True),
        })

    selected = only if only else list(tasks)
    results = {name: _safe(name, tasks[name]) for name in selected if name in tasks}
    print(f"\n{'='*60}\nRiepilogo: "
          + ", ".join(f"{k}={'OK' if v else 'skip/err'}" for k, v in results.items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="esegue tutti gli esperimenti inclusi")
    ap.add_argument("--only", nargs="+", default=None, help="es.: --only E1 E3")
    args = ap.parse_args()
    main(args.all, args.only)
