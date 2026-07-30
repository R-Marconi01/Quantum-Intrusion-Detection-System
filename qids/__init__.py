"""qids -- Simulazione classica di algoritmi QML per PCA-based Intrusion Detection.

Riproduzione degli esperimenti di:
    Bellante, Fioravanti, Carminati, Zanero, Luongo,
    "Evaluating the Potential of Quantum Machine Learning in Cybersecurity:
     A Case-Study on PCA-based Intrusion Detection Systems", arXiv:2502.11173.

Il pacchetto non simula qubit: simula i *modelli di errore* dei teoremi
B.4-B.10 del paper (tomografia di stati puri, phase estimation consistente,
amplitude estimation) e li inietta in una pipeline PCA classica.
"""

__version__ = "1.0.0"
