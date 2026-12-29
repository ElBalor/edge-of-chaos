"""Ghost-Lattice QNN — FINAL package.

The complex CP^{28} reservoir plus multi-scale (fast/slow) memory, with the
four readout numerical fixes. Drop-in for the ridge readout (alpha=100/1000,
26-era sliding window): build the feature panel, then fit exactly as before.

    from ghost_lattice import build_cross_scale_panel, ChunkedRidge
    panel = build_cross_scale_panel(windows_by_era, ids_by_era)
    model = ChunkedRidge(alpha=100.0).fit(panel[train_era], y[train_era])
    pred = model.predict(panel[valid_era])
"""

from .core import (
    # config
    N_QUBITS, SPATIAL_R, TEMPORAL_V, GAMMA, DEVICE, TAUS, GAP_MAX,
    # temporal pre-gate
    RheonTauNet, rheon_gate, batch_rheon_gate,
    # complex CP^28 upgrade
    cayley_unitary, complex_reservoir_step,
    project_cp28, gauge_invariant_quadratic_obs,
    batch_gauge_invariant_quadratic_obs,
    init_complex_reservoir, complex_taps, complex_features,
    complex_per_reservoir_features,
    # multi-scale upgrade
    causal_slow_state_panel, cross_scale_features,
    rank_normalize_columns, average_ranks,
    build_cross_scale_panel,
    # readout fixes
    ChunkedRidge,
    canonical_table, rank_average_ensemble,
    spearman_corr, era_diagnostics,
    neutralize, bmc_nbmc, fnc, neutral_churn,
    # aliases
    ComplexProjectCP28, ComplexGaugeInvariantObs,
    ComplexBatchGaugeInvariantObs, ComplexCayleyStep,
    ComplexBatchCombinedFeatures,
)

__version__ = "final-cp28-multiscale"
__all__ = [
    "N_QUBITS", "SPATIAL_R", "TEMPORAL_V", "GAMMA", "DEVICE", "TAUS",
    "GAP_MAX", "RheonTauNet", "rheon_gate", "batch_rheon_gate",
    "cayley_unitary", "complex_reservoir_step", "project_cp28",
    "gauge_invariant_quadratic_obs", "batch_gauge_invariant_quadratic_obs",
    "init_complex_reservoir", "complex_taps", "complex_features",
    "complex_per_reservoir_features", "causal_slow_state_panel",
    "cross_scale_features", "rank_normalize_columns", "average_ranks",
    "build_cross_scale_panel", "ChunkedRidge", "canonical_table",
    "rank_average_ensemble", "spearman_corr", "era_diagnostics",
    "neutralize", "bmc_nbmc", "fnc", "neutral_churn",
    "ComplexProjectCP28", "ComplexGaugeInvariantObs",
    "ComplexBatchGaugeInvariantObs", "ComplexCayleyStep",
    "ComplexBatchCombinedFeatures",
]
