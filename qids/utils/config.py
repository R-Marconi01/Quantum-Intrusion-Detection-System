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
    # ---------------------------------------------------------------- E4
    # PCC vs Ensemble PCC su CIC-IDS2017 (DDoS) (Tabella 4, Sez. 5.4)
    "E4_cicids_ensemble": {
        "dataset": "cicids2017_ddos",
        "n_train": 5000,
        "p": 0.70,
        "eps_theta": 1.0,
        "eta": 0.1,
        "eps": 1.0,
        "delta": 0.1,
        "gamma": "1/d",
        "theta_min": 0.20 ** 0.5,
        "alpha_grid": ALPHA_GRID,
        "use_minor": True,
    },
    # ---------------------------------------------------------------- E5
    # Reconstruction loss su CIC-IDS2017 (Tabella 5, Sez. 5.5)
    "E5_cicids_reconstruction": {
        "dataset": "cicids2017_full",
        "n_train": 50_000,
        "eps_theta": 0.3,
        "eps": 0.3,
        "eta": 0.00075,
        "gamma": "1/d",
        "threshold": 0.425,
        "n_quantiles": 751,
        "delta_grid": [0.01, 0.1, 0.9, 2.0],
        "sample_factor": 0.01,   # euristica s/100 (Appendice C)
        # nota: il paper cita 12 componenti (94.88%) e poi 32 (99.75%);
        # l'incoerenza e' verificata in E5 (vedi discussione Sez. 6 tesi)
        "n_components_hint": 12,
        "p_hint": 0.9975,
    },
    # ---------------------------------------------------------------- E6
    # Reconstruction loss su DARKNET (Tabella 6, Sez. 5.6)
    "E6_darknet_reconstruction": {
        "dataset": "darknet",
        "n_train": 50_000,
        "eps_theta": 0.35,
        "eps": 0.35,
        "eta": 0.0011,
        "p": 0.9965,
        "threshold": 0.443,
        # prima riga = euristica 'h' (delta=0.01 con s/100), poi degrado; il
        # delta minimo e' il working point su cui si tara la soglia (Tab. 6)
        "delta_grid": [0.01, 0.9, 2.0],
        "sample_factor": 0.01,
    },
    # ---------------------------------------------------------------- E1
    # Tomografia: bound teorico vs simulazione (Appendice C, Fig. C.6/C.7)
    "E1_tomography": {
        "dataset": "malmem",   # prima PC di CIC-MalMem-2022, d=55
        "delta_target": 0.03,
        "n_repeats": 1000,
        "n_meas_hist": 20_861,  # misure per l'istogramma (Fig. C.7)
    },
    # ---------------------------------------------------------------- E8
    # Clustering q-PCA + q-means, indice CH (Appendice E, Fig. E.8)
    "E8_clustering": {
        "dataset": "kddcup99",
        "p": 0.6,
        "eps_theta": 5.0,
        "eps": 5.0,
        "eta": 0.1,
        "delta_pca": 0.1,
        "delta_qmeans": 0.0005,
        "n_clusters_grid": list(range(10, 101, 10)),
    },
}
