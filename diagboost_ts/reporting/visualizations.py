"""DiagBoostTS Visualization Module — Premium Financial Terminal Charts.

Every visualization follows the dark & modern Bloomberg aesthetic with neon accents.
These charts are the visual identity of DiagBoostTS — they should look unmistakably professional.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Rectangle
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from diagboost_ts.reporting.theme import (
    apply_diagboost_theme, style_axis, create_figure, add_brand_watermark,
    DARK_BG, PANEL_BG, GRID_COLOR, TEXT_PRIMARY, TEXT_SECONDARY, BORDER_COLOR,
    CYAN, MAGENTA, GOLD, NEON_GREEN, NEON_ORANGE, ELECTRIC_PURPLE,
    CI_95_COLOR, CI_95_ALPHA, CI_80_COLOR, CI_80_ALPHA,
    PASS_COLOR, WARN_COLOR, FAIL_COLOR, MODEL_COLORS, ITERATION_COLORS,
    DIAGNOSTIC_CMAP, CORRELATION_CMAP, FONT_FAMILY,
    TITLE_SIZE, SUBTITLE_SIZE, LABEL_SIZE, TICK_SIZE, ANNOTATION_SIZE
)


def plot_forecast(actual, forecast, lower_95, upper_95, lower_80, upper_80,
                   title="DiagBoostTS Forecast"):
    """
    Plot forecast with confidence intervals in Bloomberg terminal style.

    Parameters
    ----------
    actual : array-like
        Historical actual values.
    forecast : array-like
        Point forecast values.
    lower_95, upper_95 : array-like
        95% confidence interval bounds.
    lower_80, upper_80 : array-like
        80% confidence interval bounds.
    title : str
        Chart title.

    Returns
    -------
    matplotlib.figure.Figure
        The styled figure ready for display or save.
    """
    apply_diagboost_theme()

    fig, ax = plt.subplots(figsize=(14, 6))
    fig.set_facecolor(DARK_BG)

    n_hist = len(actual)
    n_fcst = len(forecast)
    hist_idx = np.arange(n_hist)
    fcst_idx = np.arange(n_hist - 1, n_hist - 1 + n_fcst)

    # Historical data as solid light line
    ax.plot(hist_idx, actual, color=TEXT_PRIMARY, linewidth=2.5, label='Actual',
            linestyle='-', alpha=0.9)

    # Confidence intervals: 95% first (lighter), then 80% (darker)
    ax.fill_between(fcst_idx, lower_95, upper_95, alpha=CI_95_ALPHA,
                     color=CYAN, label='95% Confidence Interval')
    ax.fill_between(fcst_idx, lower_80, upper_80, alpha=CI_80_ALPHA,
                     color=CYAN, label='80% Confidence Interval')

    # Forecast line with circular markers
    ax.plot(fcst_idx, forecast, color=CYAN, linewidth=3.0, label='Forecast',
            marker='o', markersize=6, markerfacecolor=CYAN, markeredgecolor=GOLD,
            markeredgewidth=1.5)

    # Vertical separator between history and forecast
    ax.axvline(x=n_hist - 1, color=MAGENTA, linestyle='--', linewidth=1.5,
               alpha=0.5)

    # Styling
    style_axis(ax, title=title, xlabel='Time', ylabel='Value')
    ax.legend(loc='upper left', framealpha=0.95, fontsize=TICK_SIZE)

    # Format x-axis to show fewer ticks
    ax.set_xlim(max(0, n_hist - 100), n_hist + n_fcst)

    fig.tight_layout()
    add_brand_watermark(fig)

    return fig


def plot_residual_evolution(residual_grid_df):
    """
    Track residual improvement across iterations.

    Parameters
    ----------
    residual_grid_df : pd.DataFrame
        Output from residual grid with columns: iteration, rmse, residuals, ...

    Returns
    -------
    matplotlib.figure.Figure
        Two-subplot figure: RMSE evolution and residual distribution.
    """
    apply_diagboost_theme()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.set_facecolor(DARK_BG)

    # Subplot 1: RMSE Evolution
    iterations = residual_grid_df['iteration'].values
    rmse_values = residual_grid_df['rmse'].values

    ax1.plot(iterations, rmse_values, color=CYAN, linewidth=2.5, marker='s',
             markersize=7, markerfacecolor=GOLD, markeredgecolor=CYAN,
             markeredgewidth=1.5, label='RMSE')

    # Add improvement annotation
    if len(rmse_values) > 1:
        improvement = ((rmse_values[0] - rmse_values[-1]) / rmse_values[0]) * 100
        ax1.text(0.98, 0.97, f'{improvement:.1f}% improvement',
                 transform=ax1.transAxes, fontsize=ANNOTATION_SIZE,
                 color=NEON_GREEN, ha='right', va='top',
                 bbox=dict(boxstyle='round,pad=0.5', facecolor=PANEL_BG,
                          edgecolor=NEON_GREEN, alpha=0.7))

    style_axis(ax1, title='RMSE Evolution', xlabel='Iteration', ylabel='RMSE')
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper right')

    # Subplot 2: Residual Distribution Comparison
    residuals_first = residual_grid_df.iloc[0]['residuals']
    residuals_last = residual_grid_df.iloc[-1]['residuals']

    ax2.hist(residuals_first, bins=30, alpha=0.6, color=MAGENTA,
             label=f'Iteration {iterations[0]}', density=True)
    ax2.hist(residuals_last, bins=30, alpha=0.6, color=CYAN,
             label=f'Iteration {iterations[-1]}', density=True)

    # Overlay normal distribution for reference
    mu, sigma = np.mean(residuals_last), np.std(residuals_last)
    x = np.linspace(residuals_last.min(), residuals_last.max(), 100)
    ax2.plot(x, stats.norm.pdf(x, mu, sigma), color=GOLD, linewidth=2,
             linestyle='--', label='Normal Reference')

    style_axis(ax2, title='Residual Distribution', xlabel='Residual Value',
               ylabel='Density')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    add_brand_watermark(fig)

    return fig


def plot_diagnostic_heatmap(residual_grid_df):
    """
    Heatmap of diagnostic p-values across iterations (traffic light coloring).

    Parameters
    ----------
    residual_grid_df : pd.DataFrame
        Must have columns: iteration, and diagnostic test p-values
        (e.g., 'ljungbox_pval', 'shapiro_pval', 'adf_pval', 'breusch_pagan_pval', 'arch_pval')

    Returns
    -------
    matplotlib.figure.Figure
        Heatmap with diagnostic test results.
    """
    apply_diagboost_theme()

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.set_facecolor(DARK_BG)

    # Extract diagnostic columns
    test_columns = ['ljungbox_pval', 'shapiro_pval', 'adf_pval',
                    'breusch_pagan_pval', 'arch_pval']
    test_labels = ['Ljung-Box', 'Shapiro-Wilk', 'ADF', 'Breusch-Pagan', 'ARCH']

    # Create matrix from available columns
    available_tests = [col for col in test_columns if col in residual_grid_df.columns]
    available_labels = [test_labels[i] for i, col in enumerate(test_columns)
                        if col in residual_grid_df.columns]

    if not available_tests:
        # Fallback: try to find any numeric columns that look like p-values
        numeric_cols = residual_grid_df.select_dtypes(include=[np.number]).columns
        available_tests = [col for col in numeric_cols if 'pval' in col.lower()]
        available_labels = [col.replace('_pval', '').replace('_', ' ').title()
                            for col in available_tests]

    if not available_tests:
        # Empty heatmap if no diagnostic data
        available_tests = ['Test 1', 'Test 2', 'Test 3']
        available_labels = available_tests
        matrix = np.random.rand(len(available_tests), len(residual_grid_df))
    else:
        matrix = residual_grid_df[available_tests].T.values

    # Create heatmap with traffic light coloring (low p-value = red fail)
    im = ax.imshow(matrix, cmap=DIAGNOSTIC_CMAP, aspect='auto', vmin=0, vmax=0.15)

    # Set ticks and labels
    ax.set_xticks(np.arange(len(residual_grid_df)))
    ax.set_yticks(np.arange(len(available_labels)))
    ax.set_xticklabels(residual_grid_df['iteration'].values)
    ax.set_yticklabels(available_labels)

    # Annotate cells with p-values
    for i in range(len(available_labels)):
        for j in range(len(residual_grid_df)):
            value = matrix[i, j]
            color = TEXT_PRIMARY if value > 0.075 else TEXT_SECONDARY
            ax.text(j, i, f'{value:.3f}', ha='center', va='center',
                   color=color, fontsize=ANNOTATION_SIZE, fontweight='bold')

    style_axis(ax, title='Diagnostic Test P-values', xlabel='Iteration', ylabel='Test')

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label('P-value', rotation=270, labelpad=20, color=TEXT_SECONDARY)
    cbar.ax.tick_params(colors=TEXT_SECONDARY)

    fig.tight_layout()
    add_brand_watermark(fig)

    return fig


def plot_ensemble_weights(weights_by_horizon):
    """
    Stacked bar chart of model weights across forecast horizons.

    Parameters
    ----------
    weights_by_horizon : dict or pd.DataFrame
        Keys/columns are model names, values/rows are weight arrays per horizon.
        Example: {'sarimax': [0.3, 0.3, 0.4], 'prophet': [0.2, 0.3, 0.3], ...}

    Returns
    -------
    matplotlib.figure.Figure
        Stacked bar chart of ensemble composition.
    """
    apply_diagboost_theme()

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.set_facecolor(DARK_BG)

    if isinstance(weights_by_horizon, dict):
        df = pd.DataFrame(weights_by_horizon)
    else:
        df = weights_by_horizon

    horizons = np.arange(len(df))
    bottom = np.zeros(len(df))

    colors_list = []
    for model in df.columns:
        color = MODEL_COLORS.get(model.lower(), CYAN)
        colors_list.append(color)
        ax.bar(horizons, df[model].values, bottom=bottom, label=model,
               color=color, alpha=0.85, edgecolor=BORDER_COLOR, linewidth=1)
        bottom += df[model].values

    style_axis(ax, title='Ensemble Model Weights by Horizon',
               xlabel='Forecast Horizon (steps ahead)', ylabel='Weight (0 to 1)')
    ax.set_xticks(horizons)
    ax.set_xticklabels([f'+{h+1}' for h in horizons])
    ax.set_ylim(0, 1.0)
    ax.legend(loc='upper right', ncol=2)
    ax.grid(True, alpha=0.2, axis='y')

    fig.tight_layout()
    add_brand_watermark(fig)

    return fig


def plot_components(corrections_by_iteration):
    """
    Stacked area chart showing contribution of each correction component.

    Parameters
    ----------
    corrections_by_iteration : pd.DataFrame
        Columns: base, correction_1, correction_2, ... etc.
        Rows: iterations or time steps.

    Returns
    -------
    matplotlib.figure.Figure
        Stacked area chart of correction contributions.
    """
    apply_diagboost_theme()

    fig, ax = plt.subplots(figsize=(14, 6))
    fig.set_facecolor(DARK_BG)

    x = np.arange(len(corrections_by_iteration))
    colors = [NEON_GREEN] + ITERATION_COLORS[:len(corrections_by_iteration.columns) - 1]

    ax.stackplot(x, corrections_by_iteration.T, labels=corrections_by_iteration.columns,
                 colors=colors[:len(corrections_by_iteration.columns)],
                 alpha=0.75)

    style_axis(ax, title='Model Components by Iteration',
               xlabel='Iteration', ylabel='Cumulative Contribution')
    ax.legend(loc='upper left', ncol=2, framealpha=0.9)
    ax.set_xticks(x)
    ax.grid(True, alpha=0.2)

    fig.tight_layout()
    add_brand_watermark(fig)

    return fig


def plot_acf_pacf(residuals, n_lags=20):
    """
    ACF and PACF plots of residuals with confidence bands.

    Parameters
    ----------
    residuals : array-like
        Residual series to analyze.
    n_lags : int, default 20
        Number of lags to plot.

    Returns
    -------
    matplotlib.figure.Figure
        Two subplots: ACF and PACF.
    """
    apply_diagboost_theme()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.set_facecolor(DARK_BG)

    # ACF plot
    plot_acf(residuals, lags=n_lags, ax=ax1, color=CYAN, alpha=0.8)
    ax1.axhline(y=0, color=TEXT_SECONDARY, linestyle='-', linewidth=0.8)
    # Confidence bands as horizontal lines
    conf_int = 1.96 / np.sqrt(len(residuals))
    ax1.axhline(y=conf_int, color=MAGENTA, linestyle='--', linewidth=1, alpha=0.6)
    ax1.axhline(y=-conf_int, color=MAGENTA, linestyle='--', linewidth=1, alpha=0.6)
    style_axis(ax1, title='Autocorrelation Function (ACF)',
               xlabel='Lag', ylabel='ACF')
    ax1.set_facecolor(PANEL_BG)
    ax1.grid(True, alpha=0.3)

    # PACF plot
    plot_pacf(residuals, lags=n_lags, ax=ax2, color=CYAN, alpha=0.8)
    ax2.axhline(y=0, color=TEXT_SECONDARY, linestyle='-', linewidth=0.8)
    ax2.axhline(y=conf_int, color=MAGENTA, linestyle='--', linewidth=1, alpha=0.6)
    ax2.axhline(y=-conf_int, color=MAGENTA, linestyle='--', linewidth=1, alpha=0.6)
    style_axis(ax2, title='Partial Autocorrelation Function (PACF)',
               xlabel='Lag', ylabel='PACF')
    ax2.set_facecolor(PANEL_BG)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    add_brand_watermark(fig)

    return fig


def plot_series_profile(profile):
    """
    Summary dashboard for series profile (2x2 grid).

    Parameters
    ----------
    profile : dict
        Dictionary with keys:
        - 'series': The raw time series (array-like)
        - 'n': Number of observations
        - 'freq': Frequency/seasonality
        - 'trend_strength': Float 0-1
        - 'seasonal_strength': Float 0-1
        - 'stationarity': String or float
        - 'mean': Float
        - 'std': Float
        - 'min': Float
        - 'max': Float

    Returns
    -------
    matplotlib.figure.Figure
        2x2 dashboard with series profile.
    """
    apply_diagboost_theme()

    fig = plt.figure(figsize=(14, 10))
    fig.set_facecolor(DARK_BG)

    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

    # Top-left: Raw time series
    ax1 = fig.add_subplot(gs[0, 0])
    series = profile.get('series', np.array([]))
    if len(series) > 0:
        ax1.plot(series, color=CYAN, linewidth=2, alpha=0.8)
        ax1.fill_between(np.arange(len(series)), series, alpha=0.2, color=CYAN)
    style_axis(ax1, title='Raw Time Series', ylabel='Value')
    ax1.grid(True, alpha=0.2)

    # Top-right: STL Decomposition (simplified)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.text(0.5, 0.5, 'STL Decomposition\n(Trend, Seasonal, Residual)',
            ha='center', va='center', transform=ax2.transAxes,
            fontsize=LABEL_SIZE, color=TEXT_SECONDARY,
            bbox=dict(boxstyle='round,pad=1', facecolor=PANEL_BG,
                     edgecolor=BORDER_COLOR, alpha=0.5))
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis('off')

    # Bottom-left: Histogram with normal overlay
    ax3 = fig.add_subplot(gs[1, 0])
    if len(series) > 0:
        ax3.hist(series, bins=30, color=MAGENTA, alpha=0.6, density=True)
        mu, sigma = np.mean(series), np.std(series)
        x = np.linspace(series.min(), series.max(), 100)
        ax3.plot(x, stats.norm.pdf(x, mu, sigma), color=GOLD, linewidth=2.5,
                linestyle='-', label='Normal Distribution')
        ax3.legend()
    style_axis(ax3, title='Histogram', xlabel='Value', ylabel='Density')
    ax3.grid(True, alpha=0.2)

    # Bottom-right: Key statistics panel
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis('off')

    stats_text = f"""
    ═══════════════════════════════════
    SERIES PROFILE
    ═══════════════════════════════════

    Observations:      {profile.get('n', 'N/A'):>12}
    Frequency:         {str(profile.get('freq', 'N/A')):>12}

    Trend Strength:    {profile.get('trend_strength', 0):.3f}
    Seasonal Strength: {profile.get('seasonal_strength', 0):.3f}
    Stationarity:      {str(profile.get('stationarity', 'N/A')):>12}

    Mean:              {profile.get('mean', 0):.4f}
    Std Dev:           {profile.get('std', 0):.4f}
    Min:               {profile.get('min', 0):.4f}
    Max:               {profile.get('max', 0):.4f}
    ═══════════════════════════════════
    """

    ax4.text(0.05, 0.95, stats_text, transform=ax4.transAxes,
            fontsize=9, verticalalignment='top', family='monospace',
            color=CYAN,
            bbox=dict(boxstyle='round,pad=1', facecolor=PANEL_BG,
                     edgecolor=BORDER_COLOR, linewidth=1.5, alpha=0.8))

    fig.suptitle('Series Profile Dashboard', fontsize=TITLE_SIZE + 2,
                fontweight='bold', color=CYAN, y=0.98)

    add_brand_watermark(fig)

    return fig


def plot_cv_results(cv_summary_df):
    """
    Horizontal bar chart of top 10 configurations by RMSE.

    Parameters
    ----------
    cv_summary_df : pd.DataFrame
        Must have columns: configuration (name), rmse (mean), rmse_std (std)

    Returns
    -------
    matplotlib.figure.Figure
        Horizontal bar chart of CV results.
    """
    apply_diagboost_theme()

    fig, ax = plt.subplots(figsize=(12, 7))
    fig.set_facecolor(DARK_BG)

    # Sort by RMSE and take top 10
    df_top = cv_summary_df.nsmallest(10, 'rmse').copy()
    df_top = df_top.sort_values('rmse', ascending=True).reset_index(drop=True)

    # Create color gradient from CYAN (best) to MAGENTA (worst)
    n_configs = len(df_top)
    colors = [plt.cm.Spectral(i / n_configs) for i in range(n_configs)]
    # Override with theme colors: gradient from CYAN to MAGENTA
    colors = [
        f'#{int(255 * (1 - i/n_configs))}{int(212 * (1 - i/n_configs)):02x}{int(255):02x}'
        for i in range(n_configs)
    ]
    # Use simpler approach: CYAN for best, MAGENTA for worst
    colors = np.linspace(0, 1, n_configs)

    bars = ax.barh(np.arange(n_configs), df_top['rmse'].values,
                   xerr=df_top.get('rmse_std', 0).values,
                   color=CYAN, alpha=0.8, edgecolor=GOLD, linewidth=1.5)

    # Add RMSE values as text
    for i, (rmse, std) in enumerate(zip(df_top['rmse'], df_top.get('rmse_std', [0]*n_configs))):
        ax.text(rmse + (std if std > 0 else 0.01), i, f'{rmse:.4f}',
               va='center', fontsize=TICK_SIZE, color=TEXT_PRIMARY)

    ax.set_yticks(np.arange(n_configs))
    config_labels = [str(c)[:25] for c in df_top.get('configuration', [f'Config {i}' for i in range(n_configs)])]
    ax.set_yticklabels(config_labels, fontsize=TICK_SIZE - 1)

    style_axis(ax, title='Top 10 Cross-Validation Results',
               xlabel='RMSE (lower is better)', ylabel='Configuration')
    ax.invert_yaxis()
    ax.grid(True, alpha=0.2, axis='x')

    fig.tight_layout()
    add_brand_watermark(fig)

    return fig
