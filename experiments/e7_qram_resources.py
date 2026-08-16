"""E7 -- Resource estimation QRAM e vantaggio effettivo (Sez. 5.8).

Riproduce i numeri di ancoraggio del paper (n=1e7, d=44) e li estrapola ad
altre dimensioni di dataset, in due regimi hardware (ottimistico e
realistico). Combina le query quantistiche stimate in E6 con la latenza per
query per quantificare quanto il collo di bottiglia della QRAM eroda il
vantaggio asintotico (analisi di sensibilita' per la Sez. 6.2 della tesi).

Uso:
    python -m experiments.e7_qram_resources
"""

import numpy as np
import pandas as pd

from qids.complexity.qram import (qram_resources, effective_wallclock, REGIMES,
                                  CLASSICAL_RAM_ACCESS_S)
from qids.complexity import (classical_randomized_pca, quantum_pcc_major_cost)
from qids.utils import save_table, save_json


def main():
    print("=== E7 resource estimation QRAM ===")

    # --- 1. riproduzione del punto di ancoraggio del paper (n=1e7, d=44)
    anchors = []
    for regime in ("ottimistico", "realistico"):
        r = qram_resources(1e7, 44, regime=regime)
        anchors.append(r)
        print(f"[{regime}] address_bits={r['address_bits']}  "
              f"t_query={r['t_query_s']*1e3:.2f} ms  "
              f"physical_qubits={r['physical_qubits']:.2e}  "
              f"logical_qubits={r['logical_qubits']:.2e}")
    save_json({"anchors": anchors}, "e7_qram_anchor")

    # --- 2. estrapolazione a diverse dimensioni di dataset
    rows = []
    for n in (1e6, 1e7, 1e8, 1e9):
        for d in (44, 50, 100):
            r = qram_resources(n, d, regime="ottimistico")
            rows.append({"n": n, "d": d, "address_bits": r["address_bits"],
                         "t_query_ms": r["t_query_s"] * 1e3,
                         "physical_qubits": r["physical_qubits"],
                         "logical_qubits": r["logical_qubits"]})
    df_scale = pd.DataFrame(rows)
    save_table(df_scale, "e7_qram_scaling",
               caption="E7: risorse QRAM estrapolate a diverse dimensioni (regime ottimistico).")
    print("\n" + df_scale.to_string(index=False))

    # --- 3. vantaggio effettivo: query vs tempo di parete
    # parametri d'errore e di dataset coerenti con E3 su KDD (major-only)
    k, spectral, mu, theta, p = 6, 20.0, 400.0, 5.0, 0.70
    eps_theta, eta, eps, delta = 1.0, 0.1, 1.0, 0.1
    rows2 = []
    n_grid = np.array([1e6, 4e6, 1e7, 1e8, 1e9])
    d = 50
    q_queries = quantum_pcc_major_cost(n_grid, d, k, spectral, mu, theta, p,
                                       eps_theta, eta, eps, delta)
    c_ops = classical_randomized_pca(n_grid, d, k)
    for regime in ("ottimistico", "realistico"):
        tq_s = REGIMES[regime]["t_query_s"]
        tq, tc, speed_query = q_queries, c_ops, c_ops / q_queries
        tq_wall, tc_wall, speed_wall = effective_wallclock(q_queries, c_ops, tq_s)
        for i, n in enumerate(n_grid):
            rows2.append({
                "regime": regime, "n": n, "d": d,
                "q_queries": q_queries[i], "c_ops": c_ops[i],
                "speedup_query": speed_query[i],
                "t_quantum_s": tq_wall[i], "t_classical_s": tc_wall[i],
                "speedup_effective": speed_wall[i]})
    df_eff = pd.DataFrame(rows2)
    save_table(df_eff, "e7_effective_advantage",
               caption="E7: vantaggio in query vs vantaggio effettivo (tempo di parete).")
    print("\nVantaggio in query complexity vs effettivo (d=50):")
    print(df_eff[["regime", "n", "speedup_query", "speedup_effective"]]
          .to_string(index=False))
    return df_scale, df_eff


if __name__ == "__main__":
    main()
