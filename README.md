# qids — Simulazione classica di QML per Intrusion Detection basata su PCA

Codice della parte sperimentale della tesi **"Quantum Machine Learning per la
Cybersecurity: il caso dell'Intrusion Detection"**, riproduzione ed estensione
degli esperimenti di:

> A. Bellante, T. Fioravanti, M. Carminati, S. Zanero, A. Luongo,
> *Evaluating the Potential of Quantum Machine Learning in Cybersecurity:
> A Case-Study on PCA-based Intrusion Detection Systems*, arXiv:2502.11173 (2025).

## Obiettivo

Il pacchetto simula i modelli di
errore delle subroutine quantistiche dei Teoremi B.4–B.10 del paper (tomografia
di stati puri, phase estimation consistente, amplitude estimation) e li inietta
in una pipeline PCA classica scritta con scikit-learn e NumPy. È l'idea dello
Step 1b del framework del paper: invece di eseguire una costosa simulazione a
livello di circuito, si osserva come l'errore delle routine quantistiche si
ripercuote sulle prestazioni del rilevatore.

Quello che rende trattabile la simulazione è la seguente osservazione: 
misurare N volte uno stato sulla base computazionale equivale a
estrarre da una distribuzione multinomiale su d esiti, quindi basta la chiamata
`rng.multinomial(N, x**2)`, che costa O(d) e non O(N). Per questo motivo anche
gli esperimenti "da 10⁷–10⁸ misure" si eseguono in una frazione di secondo.

Tutto gira su CPU e con meno di 8 GB di RAM.

## Struttura del repository

```
qids/
├── qids/                       # il pacchetto
│   ├── qsim/                   # subroutine quantistiche simulate
│   │   ├── tomography.py       #   Teorema B.4 (+ euristica Appendice C)
│   │   ├── phase_estimation.py #   Teorema B.5 (consistente)
│   │   ├── amplitude_estimation.py  # Teoremi B.6/B.7
│   │   ├── qpca.py             #   Teoremi B.8 (binary search θ) + B.9 (top-k / least-q)
│   │   ├── qmeans.py           #   Teorema B.10 (q-means)
│   │   └── params.py           #   μ(X) (Def. B.3), ‖X‖, σ_min, θ, k
│   ├── models/                 # rilevatori di anomalie (Sez. 5.1)
│   │   ├── pcc.py              #   Principal Component Classifier (Shyu et al.)
│   │   ├── ensemble_pcc.py     #   Ensemble PCC (dot / coseno / correlazione)
│   │   └── reconstruction_loss.py   # SSE + soglia (Verkerken et al.)
│   ├── complexity/             # confronto costi (Step 3 + Sez. 5.8)
│   │   ├── formulas.py         #   costi classici e quantistici in query
│   │   └── qram.py             #   resource estimation QRAM
│   ├── data/loaders.py         # KDD99, CIC-IDS2017, DARKNET, MalMem2022
│   └── utils/                  # config (parametri del paper), I/O, seeding
├── experiments/                # uno script per esperimento
├── tests/                      # test unitari (verificano i bound dei teoremi)
├── data/raw/                   # dataset grezzi (vedi data/raw/README.md)
├── results/                    # CSV + LaTeX + figure generati
├── requirements.txt
└── pyproject.toml
```

I moduli `qsim`, `models` e `complexity` sono coperti dai test unitari, che ne
verificano il rispetto dei bound dei teoremi.

---

## Installazione

Serve Python 3.10 o una versione più recente. Le istruzioni sono divise per
sistema operativo, ma il procedimento è sempre lo stesso: si crea un ambiente
virtuale, si installano le dipendenze e si installa il pacchetto in modalità
editable.

### macOS (Apple Silicon o Intel)

```bash
# 1. Python: se non presente, installalo con Homebrew
#    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
brew install python@3.12          # opzionale se hai già python3

# 2. Posizionati nella cartella del progetto
cd /percorso/della/tesi/qids

# 3. Ambiente virtuale
python3 -m venv .venv
source .venv/bin/activate

# 4. Dipendenze + pacchetto
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

# 5. Verifica
pytest -q
```

### Linux (Ubuntu/Debian e derivate)

```bash
# 1. Python e venv
sudo apt update && sudo apt install -y python3 python3-venv python3-pip

# 2. Cartella del progetto
cd /percorso/della/tesi/qids

# 3. Ambiente virtuale
python3 -m venv .venv
source .venv/bin/activate

# 4. Dipendenze + pacchetto
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

# 5. Verifica
pytest -q
```

### Windows 10/11

Usa **PowerShell** (consigliato). Installa Python da
<https://www.python.org/downloads/> spuntando *"Add Python to PATH"*, oppure
`winget install Python.Python.3.12`.

```powershell
# 1. Cartella del progetto
cd C:\percorso\della\tesi\qids

# 2. Ambiente virtuale
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
# Se PowerShell blocca lo script di attivazione, esegui una volta:
#   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

# 3. Dipendenze + pacchetto
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

# 4. Verifica
pytest -q
```

Con il **Prompt dei comandi (cmd.exe)** l'unica differenza è l'attivazione:
`.\.venv\Scripts\activate.bat`.

---

## Dataset

Gli esperimenti attualmente inclusi (E0–E3b) usano solo **KDDCUP99** e, per la
versione reale di E1, la prima componente principale di **CIC-MalMem-2022**.

| Dataset | Serve per | Come ottenerlo |
|---|---|---|
| KDDCUP99 | E0, E2, E3, E3b | **automatico** via scikit-learn (nessun download) |
| CIC-MalMem-2022 | E1 (versione reale) | download manuale, oppure usa `--synthetic` |
| CIC-IDS2017 / CIC-Darknet2020 | opzionali (`--dataset` di E0/E2) | download manuale |

Se un esperimento non trova i dati che gli servono, viene saltato con un
avviso e non fa fallire l'intera esecuzione. I loader accettano indifferentemente
file `.csv` e `.parquet`, quindi vanno bene sia i CSV originali sia i mirror
compressi.

### KDDCUP99 — nessun download

Viene scaricato e messo in cache automaticamente da scikit-learn alla prima
esecuzione, tramite `sklearn.datasets.fetch_kddcup99`. Non serve fare nulla a
mano.

### Percorsi attesi

Ogni dataset scaricato a mano va messo nella sua cartella dentro `data/raw/`. I
nomi dei file non contano: i loader cercano tutti i `.csv`/`.parquet` nella
cartella.

```
data/raw/
├── malmem/        <- Obfuscated-MalMem2022.csv  (CIC-MalMem-2022, per E1 reale)
├── cicids2017/    <- gli 8 CSV "MachineLearningCVE" di CIC-IDS2017 (opzionale)
└── darknet/       <- Darknet.csv  (CIC-Darknet2020, opzionale)
```

### Via 1 (consigliata): mirror su Kaggle con la CLI `kaggle`

È la strada più comoda da automatizzare. Serve un account Kaggle gratuito e il
token API.

Preparazione, da fare una volta sola:

1. Installa la CLI: `pip install kaggle`
2. Crea il token: su <https://www.kaggle.com/settings>, nella sezione *API*,
   clicca *Create New Token*. Kaggle mostra un token nel formato `KGAT_...` 
3. Rendi il token disponibile alla CLI in uno di questi due modi (sostituisci
   `KGAT_xxx...` con il tuo token reale).

   *macOS/Linux* — variabile d'ambiente (dura per la sessione del terminale):
   ```bash
   export KAGGLE_API_TOKEN=KGAT_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
   ```
   oppure salvato in modo persistente:
   ```bash
   mkdir -p ~/.kaggle
   echo KGAT_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx > ~/.kaggle/access_token
   chmod 600 ~/.kaggle/access_token
   ```

   *Windows (PowerShell)* — variabile d'ambiente (sessione corrente):
   ```powershell
   $env:KAGGLE_API_TOKEN = "KGAT_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
   ```
   oppure persistente:
   ```powershell
   mkdir $env:USERPROFILE\.kaggle -Force | Out-Null
   "KGAT_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx" | Out-File -Encoding ascii -NoNewline $env:USERPROFILE\.kaggle\access_token
   ```

   Verifica: `kaggle datasets list` deve rispondere senza errori di
   autenticazione.

**Download e posizionamento (macOS/Linux):**

```bash
cd /percorso/della/tesi/qids

# CIC-MalMem-2022 -> data/raw/malmem/  (per E1 con dati reali)
kaggle datasets download -d dhoogla/cicmalmem2022 -p data/raw/malmem --unzip

# (opzionali, per l'uso --dataset di E0/E2)
# CIC-IDS2017 (8 CSV originali) -> data/raw/cicids2017/
kaggle datasets download -d chethuhn/network-intrusion-dataset -p data/raw/cicids2017 --unzip
# CIC-Darknet2020 -> data/raw/darknet/
kaggle datasets download -d dhoogla/cicdarknet2020 -p data/raw/darknet --unzip
```

**Windows (PowerShell)** — identico, con i percorsi in stile Windows:

```powershell
cd C:\percorso\della\tesi\qids
kaggle datasets download -d dhoogla/cicmalmem2022 -p data\raw\malmem --unzip
kaggle datasets download -d chethuhn/network-intrusion-dataset -p data\raw\cicids2017 --unzip
kaggle datasets download -d dhoogla/cicdarknet2020 -p data\raw\darknet --unzip
```

> I mirror `dhoogla/*` sono in formato `.parquet` e già ripuliti, e i loader li
> leggono direttamente. Il mirror `chethuhn/network-intrusion-dataset` contiene
> invece gli 8 CSV originali di CIC-IDS2017.

### Via 2: download manuale dai siti ufficiali (Canadian Institute for Cybersecurity)

I portali ufficiali chiedono di compilare un breve form prima del download,
quindi non si possono scaricare direttamente con `wget` o `curl`. I passaggi
sono questi:

1. **CIC-MalMem-2022** — <https://www.unb.ca/cic/datasets/malmem-2022.html>
   Scarica `Obfuscated-MalMem2022.csv` e mettilo in `data/raw/malmem/`.
2. **CIC-IDS2017** (opzionale) — <https://www.unb.ca/cic/datasets/ids-2017.html>
   Scarica l'archivio `MachineLearningCSV.zip` (cartella *MachineLearningCVE*,
   8 file), scompattalo e copia gli 8 `.csv` in `data/raw/cicids2017/`.
3. **CIC-Darknet2020** (opzionale) — <https://www.unb.ca/cic/datasets/darknet2020.html>
   Scarica `Darknet.csv` e mettilo in `data/raw/darknet/`.

### Verifica del posizionamento

```bash
python -c "from qids.data.loaders import list_tables, DATA_DIR; \
[print(d.name, '->', [f.name for f in list_tables(DATA_DIR/d.name)]) \
 for d in [DATA_DIR/'malmem', DATA_DIR/'cicids2017', DATA_DIR/'darknet'] if d.exists()]"
```

Se il comando stampa i file per la cartella `malmem`, allora E1 troverà il
vettore reale di CIC-MalMem-2022 senza problemi.

---

## Esecuzione degli esperimenti

Ogni esperimento è uno script che si lancia come modulo Python. I risultati
(file CSV, tabelle LaTeX e figure in PDF/PNG) vengono salvati nella cartella
`results/`.

```bash
# tomografia: bound teorico vs simulazione (E1, sempre eseguibile con --synthetic)
python -m experiments.e1_tomography --synthetic

# esperimenti su KDDCUP99 (scaricato in automatico)
python -m experiments.e0_baseline --dataset kddcup99   # baseline + parametri (E0)
python -m experiments.e2_dataset_params --dataset kddcup99   # μ(X), θ, k al variare di p (E2)
python -m experiments.e3_pcc_kdd                   # Tabella 3 (PCC major-only, E3)
python -m experiments.e3_pcc_kdd --minor           # Tabella C.7 (major+minor, E3b)
python -m experiments.e3_pcc_kdd --repeats 20      # con media ± deviazione standard

# runner unico
python -m experiments.run_all                      # solo E1 (sempre ok)
python -m experiments.run_all --all                # E0–E3b (KDDCUP99 è automatico)
python -m experiments.run_all --only E1 E3
```

Su Windows i comandi restano identici: `python -m` funziona allo stesso modo in
PowerShell e in cmd, purché l'ambiente virtuale sia attivo.

### Corrispondenza fra esperimenti e paper

| # | Esperimento | Riferimento | Output principale |
|---|---|---|---|
| E0 | Baseline classica + parametri | §5.2–5.3, Tab. 2 | sanity check, μ(X), ‖X‖, σ_min |
| E1 | Tomografia: bound vs simulazione | App. C, Fig. C.6–C.7 | curva N-errore, istogramma errore |
| E2 | Parametri di runtime del dataset | §4.1.2, Tab. 2 | μ(X), θ, k al variare di p |
| E3 | PCC su KDDCUP99, major only | Tab. 3 | c vs q su recall/prec/F1/acc |
| E3b | PCC major+minor | Tab. C.7 | idem, con θ_min = √0.20 |

---

## Test

I test unitari non sono solo un controllo di regressione, ma fanno parte del
lavoro di tesi: verificano empiricamente che le subroutine simulate rispettino i
bound dei teoremi. Per esempio controllano che ‖v̂−v‖₂ ≤ δ in almeno il 90% dei
run, che la phase estimation consistente rispetti |σ̂−σ| ≤ ε e restituisca la
stessa uscita su chiamate ripetute, che valga μ(X) ≤ ‖X‖_F e che i valori di
ancoraggio della QRAM coincidano con quelli del paper.

```bash
pytest -q                    # tutti i test
pytest tests/test_qpca.py -q # solo un modulo
```

---

## Riproducibilità

* Il seed globale è in `qids/utils/config.py`; ogni esperimento ne deriva un
  generatore deterministico a partire dalla coppia `(nome_esperimento, run)`,
  tramite la funzione `qids.utils.make_rng`.
* Tutti i parametri del paper (gli errori ε, δ, η, gli split, le soglie) stanno
  in un unico file, `qids/utils/config.py`.
* Ogni tabella viene salvata sia in CSV sia in LaTeX (i file `results/*.tex`).

## Estensioni rispetto al paper

Oltre alla riproduzione degli esperimenti inclusi, l'esperimento E3 aggiunge
un'analisi che nel paper non compare:

* **Varianza fra run** (opzione `--repeats N` in E3): riporto media e
  deviazione standard delle metriche quantistiche, che nel paper sono invece
  dei valori singoli. È utile perché in diverse configurazioni il modello
  quantistico risulta leggermente migliore di quello classico solo per effetto
  del seed (una debole regolarizzazione), e riportare la variabilità evita di
  scambiare questo per un vantaggio reale.

## Scelte metodologiche

In alcuni punti il paper è ambiguo e ho dovuto interpretarlo. Documento qui e
nel codice le scelte fatte, così da poterle motivare in sede di discussione.

* **Scala di θ e θ_min.** Il paper (Sez. 5.1) definisce θ come soglia su √λ_i,
  dove λ_i è l'autovalore della *covarianza* (cioè la varianza lungo la
  componente). La QPCA lavora invece sui valori singolari grezzi σ_i, legati
  agli autovalori da λ_i = σ_i²/(n−1); la condizione corretta diventa quindi
  σ_i < θ·√(n−1), implementata in `experiments/common.theta_min_to_sigma_scale`.
  Senza questa conversione θ_min = √0.20 non seleziona nessuna componente minore
  sui dati standardizzati e la recall di PCC crolla (è il caso di E3b).
* **Interpretazione di E1 (tomografia).** Il Teorema B.4 garantisce l'errore con
  probabilità ≥ 1−1/poly(d) al numero di misure teorico N = 36 d log d/δ². In E1
  sotto-campioniamo di proposito (N ridotto di circa R volte, con R stampato a
  video) per mettere alla prova l'euristica dell'Appendice C. La frazione di run
  entro il target va quindi letta come "con N ridotto di circa R volte l'errore
  resta sotto il target nell'X% dei run", e non come "la subroutine fallisce nel
  (100−X)% dei casi": al numero di misure teorico il bound è rispettato. E1
  stampa entrambe le informazioni, per evitare l'equivoco.

## Note e limiti

* I valori assoluti delle tabelle di detection possono discostarsi di qualche
  punto percentuale da quelli del paper, perché il preprocessing degli autori
  (feature selezionate, trimming, calibrazione delle soglie su validation) non è
  descritto in ogni dettaglio. Il risultato qualitativo del framework, cioè il
  fatto che il modello quantistico eguagli quello classico entro circa un punto,
  è comunque riprodotto fedelmente.
* Come specifica di riferimento ho usato il file `QuantumUtility.py` del fork
  `sq-learn` degli autori: il modulo `qids/qsim` ne re-implementa la logica in
  forma vettorizzata e testata, funzionante su una versione recente di
  scikit-learn.
