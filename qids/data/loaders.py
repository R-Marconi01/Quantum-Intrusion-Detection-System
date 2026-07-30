"""Loader e preprocessing dei dataset (Sezioni 5.3-5.6 e Appendici C/E).

Percorsi attesi (relativi alla radice del repo, cartella ``data/raw``):

    data/raw/cicids2017/*.csv        CSV "MachineLearningCVE" di CIC-IDS2017
                                     https://www.unb.ca/cic/datasets/ids-2017.html
    data/raw/darknet/Darknet.csv     CIC-Darknet2020
                                     https://www.unb.ca/cic/datasets/darknet2020.html
    data/raw/malmem/Obfuscated-MalMem2022.csv   CIC-MalMem-2022
                                     https://www.unb.ca/cic/datasets/malmem-2022.html

KDDCUP99 e' scaricato automaticamente da scikit-learn (nessun download manuale).

Preprocessing comune (come nel paper): feature numeriche, rimozione delle
feature costanti, trimming degli outlier sul training set, campionamento
sistematico, standardizzazione (o quantile transform per la Sez. 5.5).
"""

from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["DATA_DIR", "load_kddcup99", "load_cicids2017_ddos",
           "load_cicids2017_full", "load_darknet", "load_malmem_first_pc"]

# radice del repo = due livelli sopra questo file
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "raw"

_DOWNLOAD_HINTS = {
    "cicids2017": ("CIC-IDS2017 (cartella 'MachineLearningCVE' con gli 8 CSV)",
                   "https://www.unb.ca/cic/datasets/ids-2017.html"),
    "darknet": ("CIC-Darknet2020 (file Darknet.csv)",
                "https://www.unb.ca/cic/datasets/darknet2020.html"),
    "malmem": ("CIC-MalMem-2022 (file Obfuscated-MalMem2022.csv)",
               "https://www.unb.ca/cic/datasets/malmem-2022.html"),
}


def _require(path: Path, key: str) -> Path:
    if not path.exists():
        name, url = _DOWNLOAD_HINTS[key]
        raise FileNotFoundError(
            f"Dataset non trovato: {path}\n"
            f"Scaricare {name} da {url} e posizionarlo come indicato nel README.")
    return path


# ------------------------------------------------------------------ utility

def trim_outliers(X: np.ndarray, lower: float = 0.5, upper: float = 99.5) -> np.ndarray:
    """Trimming: maschera dei campioni con tutte le feature entro i percentili
    [lower, upper] (rimozione outlier prima del campionamento del training,
    come indicato in Sez. 5.3 / Appendice E)."""
    lo = np.percentile(X, lower, axis=0)
    hi = np.percentile(X, upper, axis=0)
    return np.all((X >= lo) & (X <= hi), axis=1)


def systematic_sample(n_total: int, n_wanted: int, offset: int = 0) -> np.ndarray:
    """Campionamento sistematico: n_wanted indici equispaziati su n_total."""
    if n_wanted >= n_total:
        return np.arange(n_total)
    step = n_total / n_wanted
    idx = (offset + np.arange(n_wanted) * step).astype(int)
    return np.unique(np.clip(idx, 0, n_total - 1))


def drop_constant_columns(df: pd.DataFrame) -> pd.DataFrame:
    nunique = df.nunique()
    return df.loc[:, nunique > 1]


def _clean_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Tiene solo le colonne numeriche (o convertibili a numero, come nei CSV
    KDD dove tutto arriva come object), sostituisce +-inf e NaN con 0 e rimuove
    le colonne costanti."""
    coerced = df.apply(pd.to_numeric, errors="coerce")
    # tieni le colonne con almeno il 90% di valori numerici validi
    valid = coerced.columns[coerced.notna().mean() >= 0.9]
    num = coerced[valid].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return drop_constant_columns(num)


class Standardizer:
    """StandardScaler minimale (medie/deviazioni del training set)."""

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        return self

    def transform(self, X):
        return (X - self.mean_) / self.std_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


# ------------------------------------------------------------------ KDDCUP99

def load_kddcup99(n_train: int = 5000, attack_subsample: int = 10, seed: int = 42):
    """KDDCUP99 (10%), split come in Sez. 5.3 del paper.

    * feature numeriche, feature costanti rimosse;
    * training: n_train campioni normali (trimming + campionamento sistematico);
    * test: tutti i restanti normali (~92k) + attacchi sottocampionati
      sistematicamente di un fattore ``attack_subsample`` (~39.7k, come nel
      paper: 39,674 attacchi = 396,743 / 10);
    * standardizzazione fittata sul training.

    Restituisce dict con X_train, X_test, y_test (1=attacco), feature_names,
    scaler.
    """
    from sklearn.datasets import fetch_kddcup99

    data = fetch_kddcup99(percent10=True, as_frame=True)
    df = data.frame
    labels = df["labels"].astype(str).str.strip("b'.")
    is_normal = (labels == "normal").to_numpy()
    X_num = _clean_numeric(df.drop(columns=["labels"]))
    feature_names = list(X_num.columns)
    X = X_num.to_numpy(dtype=float)

    X_normal = X[is_normal]
    X_attack = X[~is_normal]

    # trimming outlier sui normali candidati al training
    keep = trim_outliers(X_normal)
    trimmed_idx = np.where(keep)[0]
    train_local = trimmed_idx[systematic_sample(len(trimmed_idx), n_train)]
    train_mask = np.zeros(len(X_normal), dtype=bool)
    train_mask[train_local] = True

    X_train = X_normal[train_mask]
    X_test_normal = X_normal[~train_mask]
    att_idx = systematic_sample(len(X_attack), len(X_attack) // attack_subsample)
    X_test_attack = X_attack[att_idx]

    scaler = Standardizer()
    X_train_s = scaler.fit_transform(X_train)
    X_test = np.vstack([scaler.transform(X_test_normal), scaler.transform(X_test_attack)])
    y_test = np.concatenate([np.zeros(len(X_test_normal)), np.ones(len(X_test_attack))])
    return {"X_train": X_train_s, "X_test": X_test, "y_test": y_test,
            "feature_names": feature_names, "scaler": scaler}


# --------------------------------------------------------------- CIC-IDS2017

TABLE_GLOBS = ("*.csv", "*.parquet", "*.pq")


def list_tables(ddir: Path):
    """Elenca i file tabellari (CSV o parquet) in una cartella."""
    files = []
    for pat in TABLE_GLOBS:
        files.extend(ddir.glob(pat))
    return sorted(files)


def _read_table(path: Path, usecols=None):
    """Legge un file CSV o parquet in un DataFrame, con colonne ripulite."""
    path = Path(path)
    if path.suffix.lower() in (".parquet", ".pq"):
        df = pd.read_parquet(path, columns=usecols)
    else:
        df = pd.read_csv(path, skipinitialspace=True, low_memory=False, usecols=usecols)
    df.columns = df.columns.astype(str).str.strip()
    return df


def _read_cicids_files(files, usecols=None):
    frames = [_read_table(f, usecols=usecols) for f in files]
    return pd.concat(frames, ignore_index=True)


def load_cicids2017_ddos(n_train: int = 5000, n_test_normal: int = 87_300,
                         n_test_attack: int = 70_000, seed: int = 42,
                         data_dir: Path | None = None):
    """CIC-IDS2017, solo file del venerdi' pomeriggio (DDoS) -- Sez. 5.4.

    Train 5,000 normali; test 87,300 normali + 70,000 DDoS; stesso
    preprocessing di KDD (trimming, campionamento sistematico,
    standardizzazione).
    """
    ddir = Path(data_dir) if data_dir else DATA_DIR / "cicids2017"
    _require(ddir, "cicids2017")
    files = list_tables(ddir)
    ddos_files = [f for f in files if "ddos" in f.name.lower()]
    if not ddos_files:
        raise FileNotFoundError(
            f"Nessun file DDoS trovato in {ddir} (atteso il file del venerdi' "
            "pomeriggio, es. 'Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv')")
    df = _read_cicids_files(ddos_files)
    label = df["Label"].astype(str).str.upper().str.strip()
    is_normal = (label == "BENIGN").to_numpy()
    X_num = _clean_numeric(df.drop(columns=["Label"]))
    X = X_num.to_numpy(dtype=float)

    X_normal, X_attack = X[is_normal], X[~is_normal]
    keep = trim_outliers(X_normal)
    trimmed = np.where(keep)[0]
    train_local = trimmed[systematic_sample(len(trimmed), n_train)]
    train_mask = np.zeros(len(X_normal), dtype=bool)
    train_mask[train_local] = True
    rest = np.where(~train_mask)[0]
    test_norm_idx = rest[systematic_sample(len(rest), n_test_normal)]
    att_idx = systematic_sample(len(X_attack), n_test_attack)

    scaler = Standardizer()
    X_train = scaler.fit_transform(X_normal[train_mask])
    X_test = np.vstack([scaler.transform(X_normal[test_norm_idx]),
                        scaler.transform(X_attack[att_idx])])
    y_test = np.concatenate([np.zeros(len(test_norm_idx)), np.ones(len(att_idx))])
    return {"X_train": X_train, "X_test": X_test, "y_test": y_test,
            "feature_names": list(X_num.columns), "scaler": scaler}


def load_cicids2017_full(n_train: int = 50_000, n_val_normal: int = 60_000,
                         n_test_normal: int = 140_000, n_quantiles: int = 751,
                         seed: int = 42, data_dir: Path | None = None):
    """CIC-IDS2017 completo (tutti gli 8 CSV, tutti gli attacchi) -- Sez. 5.5.

    Split come nel paper (da Verkerken et al.): train 50k normali;
    validation 60k normali + 30% attacchi (~167k); test 140k normali + 70%
    attacchi (~389k). Preprocessing: quantile transform (n_quantiles=751,
    Appendice E) fittata sul training.
    """
    from sklearn.preprocessing import QuantileTransformer

    ddir = Path(data_dir) if data_dir else DATA_DIR / "cicids2017"
    _require(ddir, "cicids2017")
    files = list_tables(ddir)
    if len(files) < 8:
        print(f"[avviso] trovati {len(files)} file in {ddir}: il paper usa tutti "
              "gli 8 file MachineLearningCVE; i risultati possono differire.")
    df = _read_cicids_files(files)
    label = df["Label"].astype(str).str.upper().str.strip()
    is_normal = (label == "BENIGN").to_numpy()
    X_num = _clean_numeric(df.drop(columns=["Label"]))
    X = X_num.to_numpy(dtype=np.float32)
    del df

    X_normal, X_attack = X[is_normal], X[~is_normal]
    n_att = len(X_attack)
    rng = np.random.default_rng(seed)

    norm_idx = systematic_sample(len(X_normal), n_train + n_val_normal + n_test_normal)
    rng.shuffle(norm_idx)
    tr = norm_idx[:n_train]
    va = norm_idx[n_train:n_train + n_val_normal]
    te = norm_idx[n_train + n_val_normal:]

    att_perm = rng.permutation(n_att)
    n_att_val = int(round(0.3 * n_att))
    att_va, att_te = att_perm[:n_att_val], att_perm[n_att_val:]

    qt = QuantileTransformer(n_quantiles=n_quantiles, output_distribution="uniform",
                             subsample=200_000, random_state=seed)
    X_train = qt.fit_transform(X_normal[tr])
    X_val = np.vstack([qt.transform(X_normal[va]), qt.transform(X_attack[att_va])])
    y_val = np.concatenate([np.zeros(len(va)), np.ones(len(att_va))])
    X_test = np.vstack([qt.transform(X_normal[te]), qt.transform(X_attack[att_te])])
    y_test = np.concatenate([np.zeros(len(te)), np.ones(len(att_te))])
    return {"X_train": X_train, "X_val": X_val, "y_val": y_val,
            "X_test": X_test, "y_test": y_test,
            "feature_names": list(X_num.columns), "transformer": qt}


# ------------------------------------------------------------------ DARKNET

def _darknet_anomaly_mask(df: pd.DataFrame) -> np.ndarray:
    """Maschera booleana delle anomalie (traffico Tor/VPN) in CIC-Darknet2020.

    Individua automaticamente la colonna di label: CIC-Darknet2020 ha di solito
    una colonna 'Label' con valori {Non-Tor, NonVPN, Tor, VPN} (a volte in una
    seconda colonna 'Label.1'), ma i mirror "puliti" possono averla rinominata.
    Si sceglie allora la colonna testuale i cui valori contengono i token
    TOR/VPN, e si marca come anomalia ogni valore che contiene 'TOR' o 'VPN' ma
    non il token 'NON', cosi' che 'Non-Tor' e 'NonVPN' restino fra i normali.
    """
    # colonne non numeriche (in pandas >=3 le stringhe hanno dtype 'str', non
    # 'object', quindi si usa select_dtypes invece di == object)
    obj_cols = list(df.select_dtypes(exclude=[np.number]).columns)
    candidates = ["Label", "Label.1", "label"] + obj_cols

    def score(col):
        u = df[col].astype(str).str.upper()
        return int(u.str.contains("TOR").sum() + u.str.contains("VPN").sum())

    label_col = None
    for c in candidates:
        if c in df.columns and score(c) > 0:
            label_col = c
            break
    if label_col is None:
        raise ValueError(
            "Impossibile individuare la colonna di label Tor/VPN in DARKNET: "
            f"colonne testuali disponibili = {obj_cols}. Verifica il file scaricato.")
    u = df[label_col].astype(str).str.upper().str.strip()
    mask = (u.str.contains("TOR") | u.str.contains("VPN")) & ~u.str.contains("NON")
    return mask.to_numpy()


def load_darknet(n_train: int = 50_000, n_val_normal: int = 20_000,
                 n_val_attack: int = 10_000, n_test_normal: int = 21_000,
                 n_test_attack: int = 14_000, seed: int = 42,
                 data_dir: Path | None = None):
    """CIC-Darknet2020 -- Sez. 5.6. Normale = Non-Tor/NonVPN; anomalia =
    Tor/VPN. Feature numeriche standardizzate (media 0, varianza 1)."""
    ddir = Path(data_dir) if data_dir else DATA_DIR / "darknet"
    table = next(iter(list_tables(ddir)), None) if ddir.exists() else None
    if table is None:
        _require(ddir / "Darknet.csv", "darknet")
    df = _read_table(table)
    is_anomaly = _darknet_anomaly_mask(df)
    X_num = _clean_numeric(df)
    X = X_num.to_numpy(dtype=float)
    print(f"[darknet] {len(df)} righe: {int(is_anomaly.sum())} anomalie "
          f"(Tor/VPN, {100*is_anomaly.mean():.1f}%), {int((~is_anomaly).sum())} normali; "
          f"{X.shape[1]} feature numeriche")

    X_normal, X_attack = X[~is_anomaly], X[is_anomaly]
    rng = np.random.default_rng(seed)

    norm_idx = systematic_sample(len(X_normal), n_train + n_val_normal + n_test_normal)
    rng.shuffle(norm_idx)
    tr = norm_idx[:n_train]
    va = norm_idx[n_train:n_train + n_val_normal]
    te = norm_idx[n_train + n_val_normal:n_train + n_val_normal + n_test_normal]

    att_idx = rng.permutation(len(X_attack))
    att_va = att_idx[:n_val_attack]
    att_te = att_idx[n_val_attack:n_val_attack + n_test_attack]

    scaler = Standardizer()
    X_train = scaler.fit_transform(X_normal[tr])
    X_val = np.vstack([scaler.transform(X_normal[va]), scaler.transform(X_attack[att_va])])
    y_val = np.concatenate([np.zeros(len(va)), np.ones(len(att_va))])
    X_test = np.vstack([scaler.transform(X_normal[te]), scaler.transform(X_attack[att_te])])
    y_test = np.concatenate([np.zeros(len(te)), np.ones(len(att_te))])
    return {"X_train": X_train, "X_val": X_val, "y_val": y_val,
            "X_test": X_test, "y_test": y_test,
            "feature_names": list(X_num.columns), "scaler": scaler}


# ------------------------------------------------------- CIC-MalMem-2022 (E1)

def load_malmem_first_pc(data_dir: Path | None = None):
    """Prima componente principale di CIC-MalMem-2022 standardizzato
    (d=55), il vettore usato in Appendice C per gli esperimenti di
    tomografia. Restituisce (v, d)."""
    ddir = Path(data_dir) if data_dir else DATA_DIR / "malmem"
    table = next(iter(list_tables(ddir)), None) if ddir.exists() else None
    if table is None:
        _require(ddir / "Obfuscated-MalMem2022.csv", "malmem")
    df = _read_table(table)
    # tieni TUTTE le feature numeriche (55), incluse le eventuali costanti, per
    # riprodurre la dimensione d=55 dell'Appendice C: una colonna costante,
    # standardizzata, diventa 0 e non altera la prima PC ma preserva d.
    coerced = df.apply(pd.to_numeric, errors="coerce")
    valid = coerced.columns[coerced.notna().mean() >= 0.9]
    X_num = coerced[valid].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X = Standardizer().fit_transform(X_num.to_numpy(dtype=float))
    G = X.T @ X
    evals, evecs = np.linalg.eigh(G)
    v = evecs[:, -1]
    print(f"[malmem] {X.shape[0]} righe, d={X.shape[1]} feature numeriche")
    return v / np.linalg.norm(v), v.size
