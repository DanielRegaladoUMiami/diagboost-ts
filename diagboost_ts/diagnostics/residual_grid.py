"""Residual tracking grid — audit trail of the diagnostic loop.

This module implements the ResidualGrid class that maintains a comprehensive
tracking table of all iterations through the diagnostic-correction loop.

The grid records:
  - Model performance metrics (RMSE, MAE, MASE)
  - Diagnostic test results (p-values for all 7 tests)
  - Corrective action taken
  - Performance improvement

This audit trail enables analysis of the algorithm's progression and provides
transparency into what corrections were applied and their effectiveness.
"""
import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from dataclasses import dataclass


@dataclass
class IterationRecord:
    """Record of one iteration in the diagnostic loop.

    Attributes:
        iteration: Iteration number (0-indexed)
        window_type: Type of cross-validation window (e.g., 'train', 'validation', 'test')
        model_name: Name/type of the base model used
        rmse: Root mean squared error
        mae: Mean absolute error
        mase: Mean absolute scaled error
        ljung_box_p: P-value from Ljung-Box autocorrelation test
        shapiro_p: P-value from Shapiro-Wilk normality test
        adf_p: P-value from Augmented Dickey-Fuller stationarity test
        breusch_pagan_p: P-value from Breusch-Pagan heteroscedasticity test
        acf_lag1: ACF value at lag 1
        arch_p: P-value from ARCH volatility test
        exog_rho_max: Maximum absolute correlation with exogenous variables
        action_taken: Name of corrective action applied (e.g., 'ar_correction', 'stop')
        improvement_pct: Percentage improvement in RMSE vs. previous iteration
    """
    iteration: int
    window_type: str
    model_name: str
    rmse: float
    mae: float
    mase: float
    ljung_box_p: float
    shapiro_p: float
    adf_p: float
    breusch_pagan_p: float
    acf_lag1: float
    arch_p: float
    exog_rho_max: float
    action_taken: str
    improvement_pct: float


class ResidualGrid:
    """Maintains the full diagnostic tracking table across iterations.

    The ResidualGrid is the audit trail of the algorithm, recording what
    happened at each iteration: model performance, diagnostic test results,
    actions taken, and improvement achieved.

    Methods:
        add_record: Manually add an IterationRecord
        add_from_diagnostics: Add record from battery results (preferred)
        to_dataframe: Convert records to pandas DataFrame for inspection
        get_improvement_trajectory: Get RMSE values across iterations
        get_action_frequency: Get count of each action type used
    """

    def __init__(self):
        """Initialize the residual grid."""
        self.records: List[IterationRecord] = []

    def add_record(self, record: IterationRecord) -> None:
        """Manually add an iteration record.

        Args:
            record: IterationRecord to add
        """
        self.records.append(record)

    def add_from_diagnostics(self, iteration: int,
                              window_type: str,
                              model_name: str,
                              rmse: float,
                              mae: float,
                              mase: float,
                              diagnostics,
                              action: str,
                              prev_rmse: Optional[float] = None) -> None:
        """Add record from diagnostic battery result.

        This is the preferred method, as it extracts test results automatically
        from a DiagnosticBatteryResult object.

        Args:
            iteration: Iteration number
            window_type: Cross-validation window type ('train', 'validation', 'test')
            model_name: Name of the model used
            rmse: Root mean squared error on this window
            mae: Mean absolute error
            mase: Mean absolute scaled error
            diagnostics: DiagnosticBatteryResult from the battery
            action: Corrective action taken
            prev_rmse: Previous iteration's RMSE (for improvement calculation)
        """
        improvement = 0.0
        if prev_rmse and prev_rmse > 0:
            improvement = (prev_rmse - rmse) / prev_rmse * 100

        # Extract test results safely
        results = diagnostics.results if hasattr(diagnostics, 'results') else {}

        def get_value(test_name: str, attr: str, default: float) -> float:
            """Safely extract value from diagnostic result."""
            if test_name in results:
                return getattr(results[test_name], attr, default)
            return default

        record = IterationRecord(
            iteration=iteration,
            window_type=window_type,
            model_name=model_name,
            rmse=rmse,
            mae=mae,
            mase=mase,
            ljung_box_p=get_value('ljung_box', 'p_value', 1.0),
            shapiro_p=get_value('shapiro_wilk', 'p_value', 1.0),
            adf_p=get_value('adf_residuals', 'p_value', 0.001),
            breusch_pagan_p=get_value('breusch_pagan', 'p_value', 1.0),
            acf_lag1=get_value('acf_lag1', 'statistic', 0.0),
            arch_p=get_value('arch', 'p_value', 1.0),
            exog_rho_max=get_value('exog_correlation', 'statistic', 0.0),
            action_taken=action,
            improvement_pct=improvement
        )
        self.records.append(record)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert all records to a pandas DataFrame.

        Returns a comprehensive DataFrame with one row per iteration,
        showing all metrics and test results. Good for inspection
        and analysis of the algorithm's progression.

        Returns:
            DataFrame with columns for iteration, metrics, test p-values,
            action taken, and improvement percentage
        """
        if not self.records:
            return pd.DataFrame()

        rows = []
        for r in self.records:
            rows.append({
                'Iter': r.iteration,
                'Window': r.window_type,
                'Model': r.model_name,
                'RMSE': round(r.rmse, 4),
                'MAE': round(r.mae, 4),
                'MASE': round(r.mase, 4),
                'LB_p': round(r.ljung_box_p, 4),
                'SW_p': round(r.shapiro_p, 4),
                'ADF_p': round(r.adf_p, 4),
                'BP_p': round(r.breusch_pagan_p, 4),
                'ACF₁': round(r.acf_lag1, 4),
                'ARCH_p': round(r.arch_p, 4),
                'Exog_ρ': round(r.exog_rho_max, 4),
                'Action': r.action_taken,
                'Δ%': round(r.improvement_pct, 2),
            })

        return pd.DataFrame(rows)

    def get_improvement_trajectory(self) -> List[float]:
        """Get RMSE values across all iterations.

        Returns:
            List of RMSE values in chronological order
        """
        return [r.rmse for r in self.records]

    def get_action_frequency(self) -> Dict[str, int]:
        """Count how many times each action was taken.

        Returns:
            Dictionary mapping action names to counts
        """
        freq = {}
        for r in self.records:
            freq[r.action_taken] = freq.get(r.action_taken, 0) + 1
        return freq

    def get_best_iteration(self) -> Optional[IterationRecord]:
        """Get the iteration with the lowest RMSE.

        Returns:
            IterationRecord with best RMSE, or None if grid is empty
        """
        if not self.records:
            return None
        return min(self.records, key=lambda r: r.rmse)

    def get_test_pass_rates(self) -> Dict[str, float]:
        """Compute pass rate for each diagnostic test across iterations.

        A test passes if its p-value exceeds 0.05 (standard alpha level).
        ACF lag-1 passes if absolute value is <= 0.2.
        Exog correlation passes if absolute value is <= 0.15.

        Returns:
            Dictionary mapping test names to pass rates (0-1)
        """
        if not self.records:
            return {}

        test_fields = {
            'ljung_box_p': lambda p: p > 0.05,
            'shapiro_p': lambda p: p > 0.05,
            'adf_p': lambda p: p < 0.05,  # Note: ADF rejects H0 (non-stationary)
            'breusch_pagan_p': lambda p: p > 0.05,
            'arch_p': lambda p: p > 0.05,
            'acf_lag1': lambda v: abs(v) <= 0.2,
            'exog_rho_max': lambda v: abs(v) <= 0.15,
        }

        pass_counts = {name: 0 for name in test_fields}
        for r in self.records:
            for field_name, test_fn in test_fields.items():
                value = getattr(r, field_name)
                if test_fn(value):
                    pass_counts[field_name] += 1

        n = len(self.records)
        return {name: pass_counts[name] / n for name in test_fields}

    def summary_table(self) -> str:
        """Generate a text summary table of key metrics.

        Returns:
            Formatted string with summary statistics
        """
        if not self.records:
            return "No records in grid."

        first = self.records[0]
        last = self.records[-1]
        best = self.get_best_iteration()

        lines = [
            "=" * 60,
            "RESIDUAL GRID SUMMARY",
            "=" * 60,
            f"Total iterations: {len(self.records)}",
            f"",
            f"First iteration:  RMSE = {first.rmse:.4f}, Action: {first.action_taken}",
            f"Last iteration:   RMSE = {last.rmse:.4f}, Action: {last.action_taken}",
            f"Best iteration:   RMSE = {best.rmse:.4f} (Iter #{best.iteration})",
            f"",
            f"Total improvement: {self.total_improvement_pct:.2f}%",
            f"Avg improvement per iteration: {self.avg_improvement_pct:.2f}%",
            "=" * 60,
        ]

        return "\n".join(lines)

    @property
    def n_iterations(self) -> int:
        """Number of iterations recorded."""
        return len(self.records)

    @property
    def final_rmse(self) -> float:
        """RMSE from the final iteration, or infinity if no records."""
        return self.records[-1].rmse if self.records else float('inf')

    @property
    def initial_rmse(self) -> float:
        """RMSE from the first iteration, or infinity if no records."""
        return self.records[0].rmse if self.records else float('inf')

    @property
    def total_improvement_pct(self) -> float:
        """Total percentage improvement from first to last iteration.

        Returns:
            Percentage improvement (0-100+), or 0 if fewer than 2 records
        """
        if len(self.records) < 2:
            return 0.0
        first_rmse = self.records[0].rmse
        last_rmse = self.records[-1].rmse
        if first_rmse == 0:
            return 0.0
        return (first_rmse - last_rmse) / first_rmse * 100

    @property
    def avg_improvement_pct(self) -> float:
        """Average improvement per iteration.

        Returns:
            Average percentage improvement per step
        """
        if len(self.records) < 2:
            return 0.0
        return self.total_improvement_pct / (len(self.records) - 1)

    @property
    def models_used(self) -> List[str]:
        """Get unique model names used across iterations.

        Returns:
            List of unique model names
        """
        return list(set(r.model_name for r in self.records))

    @property
    def windows_used(self) -> List[str]:
        """Get unique window types used across iterations.

        Returns:
            List of unique window types
        """
        return list(set(r.window_type for r in self.records))
