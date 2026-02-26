"""Diagnostic-to-action decision matrix.

Maps diagnostic test failures to corrective actions with priority levels and
detailed metadata about implementation. This module defines the catalog of
all possible corrections that can be applied in response to diagnostic failures.

The decision matrix is used by the CorrectionEngine to select and apply
appropriate corrections based on the results of the diagnostic battery.
"""
from dataclasses import dataclass
from typing import Dict, Optional, Any


@dataclass
class CorrectionAction:
    """A corrective action to apply when diagnostics fail.

    Attributes:
        action_type: Unique identifier (e.g., 'ar_correction', 'transform_correction')
        priority: Numeric priority (lower = higher priority across the action catalog)
        description: Human-readable description of what the action does
        parameters: Dictionary of default parameters for this correction type
        is_additive: True if correction adds to base forecast; False if it replaces
    """
    action_type: str
    priority: int
    description: str
    parameters: Dict[str, Any]
    is_additive: bool


# Catalog of all diagnostic corrections
DIAGNOSTIC_ACTIONS = {
    'ar_correction': CorrectionAction(
        action_type='ar_correction',
        priority=1,
        description='Add AR component to capture residual autocorrelation',
        parameters={
            'method': 'pacf_guided',
            'max_order': 12,
            'ic_method': 'aic',
        },
        is_additive=True
    ),

    'transform_correction': CorrectionAction(
        action_type='transform_correction',
        priority=2,
        description='Apply or change transformation to stabilize variance',
        parameters={
            'method': 'next_in_grid',
            'grid': ['identity', 'log', 'sqrt', 'box_cox'],
        },
        is_additive=False
    ),

    'fourier_correction': CorrectionAction(
        action_type='fourier_correction',
        priority=3,
        description='Add Fourier terms to capture remaining seasonality',
        parameters={
            'method': 'spectral_peak',
            'max_harmonics': 5,
        },
        is_additive=True
    ),

    'feature_addition': CorrectionAction(
        action_type='feature_addition',
        priority=4,
        description='Add correlated exogenous variable as feature to model',
        parameters={
            'method': 'residual_correlation',
            'max_features_to_add': 3,
        },
        is_additive=True
    ),

    'differencing_adjustment': CorrectionAction(
        action_type='differencing_adjustment',
        priority=5,
        description='Increase fractional differencing parameter to achieve stationarity',
        parameters={
            'd_increment': 0.1,
            'max_d': 1.0,
        },
        is_additive=False
    ),

    'garch_correction': CorrectionAction(
        action_type='garch_correction',
        priority=6,
        description='Apply GARCH-type volatility correction to residuals',
        parameters={
            'method': 'garch_11',
            'p': 1,
            'q': 1,
        },
        is_additive=True
    ),

    'uncertainty_switch': CorrectionAction(
        action_type='uncertainty_switch',
        priority=7,
        description='Switch to conformal prediction intervals for robustness to non-normality',
        parameters={
            'method': 'conformal',
            'alpha': 0.05,
        },
        is_additive=False
    ),

    'stop': CorrectionAction(
        action_type='stop',
        priority=0,
        description='Residuals are white noise — no correction needed',
        parameters={},
        is_additive=False
    ),
}


def get_correction_action(action_name: str) -> CorrectionAction:
    """Get the correction action definition by name.

    Returns the CorrectionAction object for the specified action type.
    If the action_name is not found, returns the 'stop' action.

    Args:
        action_name: Name of the correction action
                    (e.g., 'ar_correction', 'transform_correction')

    Returns:
        CorrectionAction dataclass instance
    """
    return DIAGNOSTIC_ACTIONS.get(action_name, DIAGNOSTIC_ACTIONS['stop'])


def list_all_actions() -> Dict[str, CorrectionAction]:
    """Get all available correction actions.

    Returns:
        Dictionary mapping action names to CorrectionAction instances
    """
    return DIAGNOSTIC_ACTIONS.copy()


def get_action_by_priority() -> list:
    """Get all actions sorted by priority (lowest priority number first).

    Returns:
        List of (action_name, CorrectionAction) tuples sorted by priority
    """
    sorted_items = sorted(
        DIAGNOSTIC_ACTIONS.items(),
        key=lambda x: x[1].priority
    )
    return sorted_items
