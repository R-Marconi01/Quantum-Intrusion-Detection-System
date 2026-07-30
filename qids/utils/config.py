"""Parametri degli esperimenti, presi dal paper (arXiv:2502.11173).

Ogni voce raccoglie i parametri d'errore e di split usati nel paper cosi'
che gli script E* siano riproducibili da un solo file. I riferimenti alle
sezioni/tabelle sono nei commenti.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "results" / "figures"

GLOBAL_SEED = 20250217  # seed globale (data arXiv del paper)

# range di alpha (false alarm rate) comune alle tabelle 3, 4, C.7
ALPHA_GRID = [0.01, 0.02, 0.04, 0.06, 0.08, 0.10]

EXPERIMENTS = {
    # ---------------------------------------------------------------- E3
    # PCC major-only su KDDCUP99 (Tabella 3, Sez. 5.3)
    "E3_kdd_pcc_major": {
        "dataset": "kddcup99",
        "n_train": 5000,
        "p": 0.70,          # varianza spiegata (PCA70/QPCA70)
        "eps_theta": 1.0,   # errore su sigma nella binary search
        "eta": 0.1,         # tolleranza su p
        "eps": 1.0,         # errore su sigma in estrazione
        "delta": 0.1,       # errore l2 sulle componenti (tomografia)
        "gamma": None,
        "alpha_grid": ALPHA_GRID,
        "use_minor": False,
    },
    # ---------------------------------------------------------------- E3b
    # PCC major+minor su KDDCUP99 (Tabella C.7, Appendice D)
    "E3b_kdd_pcc_major_minor": {
        "dataset": "kddcup99",
        "n_train": 5000,
        "p": 0.70,
        "eps_theta": 1.0,
        "eta": 0.1,
        "eps": 1.0,
        "delta": 0.1,
        "theta_min": 0.20 ** 0.5,   # theta_min = sqrt(0.20)
        "alpha_grid": ALPHA_GRID,
        "use_minor": True,
    },
    # ---------------------------------------------------------------- E1
    # Tomografia: bound teorico vs simulazione (Appendice C, Fig. C.6/C.7)
    "E1_tomography": {
        "dataset": "malmem",   # prima PC di CIC-MalMem-2022, d=55
        "delta_target": 0.03,
        "n_repeats": 1000,
        "n_meas_hist": 20_861,  # misure per l'istogramma (Fig. C.7)
    },
}
