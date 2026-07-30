"""Simulazione classica delle subroutine quantistiche (Teoremi B.4-B.10)."""

from .tomography import tomography_l2, tomography_linf, n_measurements_l2
from .phase_estimation import (
    ConsistentPhaseEstimator,
    phase_estimation_sample,
    consistent_phase_estimation_sample,
)
from .amplitude_estimation import amplitude_estimation, median_evaluation
from .qpca import QPCA, quantum_binary_search_theta
from .qmeans import q_means
from .params import (
    mu,
    best_mu,
    spectral_norm,
    frobenius_norm,
    dataset_parameters,
)
