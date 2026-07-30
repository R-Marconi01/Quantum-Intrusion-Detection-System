"""Confronto delle complessita' classiche/quantistiche (Step 3 + Sezione 5.8)."""

from .formulas import (
    classical_randomized_pca,
    classical_full_svd,
    quantum_binary_search_cost,
    quantum_topk_extraction_cost,
    quantum_leastq_extraction_cost,
    quantum_pcc_major_cost,
    quantum_pcc_major_minor_cost,
    crossover_n,
)
from .qram import qram_resources, effective_wallclock
