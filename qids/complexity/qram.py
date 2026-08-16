"""Resource estimation della QRAM (Sezione 5.8 del paper).

Il paper riporta, per un dataset n=1e7, d=44 memorizzato in KP-tree
(O(nd log(nd)) nodi, spazio di indirizzi di 34 bit, parola da 1 bit),
i costi del circuito Bucket-Brigade parallelo di Di Matteo et al.:

    qubit logici  1.37e11      profondita' 539
    T-count       3.61e11      T-depth 67
    Clifford      9.28e11

e, con surface code difettivo su hardware superconduttivo:
    regime ottimistico (gate err 1e-5, ciclo 200 ns):  t_query ~ 1.07 ms,
        2.08e14 qubit fisici;
    regime realistico  (gate err 1e-3, ciclo 1 us):    t_query ~ 28.1 ms,
        7.31e16 qubit fisici.

Questo modulo non rifa' la resource estimation di Di Matteo et al.: si limita a
estrapolare quei punti di ancoraggio con le leggi di scala del circuito
Bucket-Brigade (qubit e T-count ~ O(2^b) nel numero b di bit di indirizzo,
profondita' ~ O(b)). E' un'approssimazione, e come tale va intesa: e' comunque
sufficiente per l'analisi di sensibilita' del "vantaggio effettivo" svolta in E7.
"""

import numpy as np

__all__ = ["address_bits", "qram_resources", "effective_wallclock",
           "REGIMES"]

# punto di ancoraggio del paper (b = 34 bit di indirizzo)
_ANCHOR_BITS = 34
_ANCHOR = {
    "logical_qubits": 1.37e11,
    "t_count": 3.61e11,
    "clifford_count": 9.28e11,
    "depth": 539.0,
    "t_depth": 67.0,
}

# regimi hardware della Sezione 5.8: tempo per query e qubit fisici
REGIMES = {
    "ottimistico": {"t_query_s": 1.07e-3, "physical_qubits": 2.08e14,
                    "gate_error": 1e-5, "cycle_s": 200e-9},
    "realistico": {"t_query_s": 28.1e-3, "physical_qubits": 7.31e16,
                   "gate_error": 1e-3, "cycle_s": 1e-6},
}

CLASSICAL_RAM_ACCESS_S = 1e-9  # accesso RAM classica ~ nanosecondi


def address_bits(n, d, word_bits: int = 1) -> int:
    """Bit di indirizzo per un KP-tree di O(nd log2(nd)) nodi con parola
    di word_bits bit (il paper usa word_bits=1, scelta ottimistica)."""
    nodes = n * d * np.log2(n * d)
    return int(np.ceil(np.log2(nodes / word_bits)))


def qram_resources(n, d, regime: str = "ottimistico", word_bits: int = 1) -> dict:
    """Stima le risorse QRAM per un dataset n x d estrapolando dall'ancora.

    Leggi di scala usate (Bucket-Brigade parallelo):
        qubit logici, T-count, Clifford ~ 2^(b - 34) * valore_ancora
        profondita', t_query            ~ (b / 34)   * valore_ancora
        qubit fisici                    ~ 2^(b - 34) * valore_ancora
    """
    b = address_bits(n, d, word_bits)
    scale_exp = 2.0 ** (b - _ANCHOR_BITS)
    scale_lin = b / _ANCHOR_BITS
    reg = REGIMES[regime]
    return {
        "regime": regime,
        "address_bits": b,
        "logical_qubits": _ANCHOR["logical_qubits"] * scale_exp,
        "t_count": _ANCHOR["t_count"] * scale_exp,
        "clifford_count": _ANCHOR["clifford_count"] * scale_exp,
        "depth": _ANCHOR["depth"] * scale_lin,
        "t_depth": _ANCHOR["t_depth"] * scale_lin,
        "t_query_s": reg["t_query_s"] * scale_lin,
        "physical_qubits": reg["physical_qubits"] * scale_exp,
    }


def effective_wallclock(quantum_queries, classical_ops,
                        t_query_s: float, t_ram_s: float = CLASSICAL_RAM_ACCESS_S):
    """Vantaggio 'effettivo': converte query quantistiche e operazioni
    classiche in tempo di parete usando la latenza per query QRAM e per
    accesso RAM. Restituisce (t_quantum_s, t_classical_s, speedup)."""
    tq = np.asarray(quantum_queries, dtype=float) * t_query_s
    tc = np.asarray(classical_ops, dtype=float) * t_ram_s
    return tq, tc, tc / tq
