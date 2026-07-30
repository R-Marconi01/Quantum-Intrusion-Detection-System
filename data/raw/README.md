# Dataset grezzi

**KDDCUP99** e la modalità sintetica di **E1** non richiedono nulla: KDD è
scaricato in automatico da scikit-learn.

Per E1 con dati reali (CIC-MalMem-2022) e per l'uso opzionale di CIC-IDS2017 e
CIC-Darknet2020 servono i dataset qui sotto. I loader leggono sia `.csv` sia
`.parquet`; i nomi dei file non contano, conta la cartella. Istruzioni complete
(CLI Kaggle e download manuale, per macOS/Linux e Windows) nel README
principale, sezione **Dataset**.

## Percorsi attesi

```
data/raw/cicids2017/    -> 8 CSV "MachineLearningCVE" di CIC-IDS2017
data/raw/darknet/       -> Darknet.csv (CIC-Darknet2020)
data/raw/malmem/        -> Obfuscated-MalMem2022.csv (CIC-MalMem-2022)
```

## Download rapido con la CLI Kaggle

Preparazione: `pip install kaggle`, poi crea il token da
<https://www.kaggle.com/settings> (*API → Create New Token*). Kaggle mostra un
token `KGAT_...` (copialo subito): rendilo disponibile alla CLI con la
variabile d'ambiente `KAGGLE_API_TOKEN` oppure salvandolo in
`~/.kaggle/access_token` (macOS/Linux) / `%USERPROFILE%\.kaggle\access_token`
(Windows). Non committare il token nel repo.

macOS/Linux:
```bash
export KAGGLE_API_TOKEN=KGAT_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```
Windows (PowerShell):
```powershell
$env:KAGGLE_API_TOKEN = "KGAT_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
```

```bash
kaggle datasets download -d chethuhn/network-intrusion-dataset -p data/raw/cicids2017 --unzip
kaggle datasets download -d dhoogla/cicdarknet2020            -p data/raw/darknet    --unzip
kaggle datasets download -d dhoogla/cicmalmem2022             -p data/raw/malmem     --unzip
```

## Siti ufficiali (Canadian Institute for Cybersecurity)

Richiedono la compilazione di un form (non scaricabili con wget/curl diretto):

* CIC-IDS2017     — https://www.unb.ca/cic/datasets/ids-2017.html
* CIC-Darknet2020 — https://www.unb.ca/cic/datasets/darknet2020.html
* CIC-MalMem-2022 — https://www.unb.ca/cic/datasets/malmem-2022.html
