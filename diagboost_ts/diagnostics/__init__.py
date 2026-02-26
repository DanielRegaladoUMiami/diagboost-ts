"""Diagnostic engine: test battery, decision matrix, corrections."""
from diagboost_ts.diagnostics.battery import run_diagnostic_battery, DiagnosticBatteryResult
from diagboost_ts.diagnostics.decision_matrix import get_correction_action
from diagboost_ts.diagnostics.corrections import CorrectionEngine
from diagboost_ts.diagnostics.residual_grid import ResidualGrid

__all__ = [
    'run_diagnostic_battery',
    'DiagnosticBatteryResult',
    'get_correction_action',
    'CorrectionEngine',
    'ResidualGrid',
]
