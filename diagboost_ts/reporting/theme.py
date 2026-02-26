"""DiagBoostTS Visual Theme — Dark & Modern.

Bloomberg terminal aesthetic with neon accents (cyan, magenta, gold).
Every chart produced by DiagBoostTS has this unmistakable signature look.
"""
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

# ═══════════════════════════════════════════════════════════
#                    COLOR PALETTE
# ═══════════════════════════════════════════════════════════

# Core colors
DARK_BG = '#0D1117'          # Near-black background
PANEL_BG = '#161B22'         # Slightly lighter panel background
GRID_COLOR = '#21262D'       # Subtle grid
TEXT_PRIMARY = '#E6EDF3'     # White-ish text
TEXT_SECONDARY = '#8B949E'   # Muted gray text
TEXT_ACCENT = '#58A6FF'      # Blue accent text
BORDER_COLOR = '#30363D'     # Panel borders

# Neon accent palette
CYAN = '#00D4FF'             # Primary accent — forecasts, primary lines
MAGENTA = '#FF006E'          # Secondary accent — errors, alerts
GOLD = '#FFD700'             # Tertiary — highlights, important markers
NEON_GREEN = '#39FF14'       # Success/pass indicators
NEON_ORANGE = '#FF6B35'      # Warning indicators
ELECTRIC_PURPLE = '#BF40BF'  # Bayesian/uncertainty elements
SOFT_BLUE = '#58A6FF'        # Links, secondary info

# Confidence interval colors (with alpha)
CI_95_COLOR = '#00D4FF'      # 95% interval fill
CI_95_ALPHA = 0.15
CI_80_COLOR = '#00D4FF'      # 80% interval fill
CI_80_ALPHA = 0.30

# Diagnostic heatmap colors
PASS_COLOR = NEON_GREEN
WARN_COLOR = GOLD
FAIL_COLOR = MAGENTA

# Model colors (for ensemble plots)
MODEL_COLORS = {
    'sarimax': CYAN,
    'prophet': MAGENTA,
    'bsts': ELECTRIC_PURPLE,
    'ensemble': GOLD,
    'actual': TEXT_PRIMARY,
    'naive': TEXT_SECONDARY,
}

# Sequential palette for iterations
ITERATION_COLORS = [
    '#FF006E', '#FF3D8F', '#FF6BB0', '#FF99D1',  # Magenta gradient (early)
    '#FFD700', '#FFE44D',                          # Gold (middle)
    '#39FF14', '#66FF47',                          # Green (converging)
    '#00D4FF', '#4DE1FF',                          # Cyan (final)
]

# ═══════════════════════════════════════════════════════════
#                    CUSTOM COLORMAPS
# ═══════════════════════════════════════════════════════════

# Diagnostic heatmap: Red → Yellow → Green (traffic light)
DIAGNOSTIC_CMAP = LinearSegmentedColormap.from_list(
    'diagboost_diagnostic',
    [(0.0, FAIL_COLOR), (0.5, GOLD), (1.0, NEON_GREEN)],
    N=256
)

# Correlation heatmap
CORRELATION_CMAP = LinearSegmentedColormap.from_list(
    'diagboost_corr',
    [(0.0, MAGENTA), (0.5, DARK_BG), (1.0, CYAN)],
    N=256
)

# ═══════════════════════════════════════════════════════════
#                    FONT SETTINGS
# ═══════════════════════════════════════════════════════════

FONT_FAMILY = 'monospace'  # Terminal aesthetic
TITLE_SIZE = 16
SUBTITLE_SIZE = 12
LABEL_SIZE = 11
TICK_SIZE = 9
ANNOTATION_SIZE = 8
BRAND_SIZE = 7

# ═══════════════════════════════════════════════════════════
#                    STYLE APPLICATION
# ═══════════════════════════════════════════════════════════

def apply_diagboost_theme():
    """Apply the DiagBoostTS dark theme globally to matplotlib."""
    plt.style.use('dark_background')

    mpl.rcParams.update({
        # Figure
        'figure.facecolor': DARK_BG,
        'figure.edgecolor': BORDER_COLOR,
        'figure.figsize': (14, 7),
        'figure.dpi': 100,

        # Axes
        'axes.facecolor': PANEL_BG,
        'axes.edgecolor': BORDER_COLOR,
        'axes.labelcolor': TEXT_PRIMARY,
        'axes.labelsize': LABEL_SIZE,
        'axes.titlesize': TITLE_SIZE,
        'axes.titleweight': 'bold',
        'axes.grid': True,
        'axes.spines.top': False,
        'axes.spines.right': False,

        # Grid
        'grid.color': GRID_COLOR,
        'grid.alpha': 0.6,
        'grid.linewidth': 0.5,
        'grid.linestyle': '--',

        # Text
        'text.color': TEXT_PRIMARY,
        'font.family': FONT_FAMILY,
        'font.size': TICK_SIZE,

        # Ticks
        'xtick.color': TEXT_SECONDARY,
        'ytick.color': TEXT_SECONDARY,
        'xtick.labelsize': TICK_SIZE,
        'ytick.labelsize': TICK_SIZE,

        # Legend
        'legend.facecolor': PANEL_BG,
        'legend.edgecolor': BORDER_COLOR,
        'legend.fontsize': TICK_SIZE,
        'legend.framealpha': 0.9,

        # Lines
        'lines.linewidth': 2.0,
        'lines.antialiased': True,

        # Savefig
        'savefig.facecolor': DARK_BG,
        'savefig.edgecolor': DARK_BG,
        'savefig.bbox': 'tight',
        'savefig.dpi': 150,
    })


def style_axis(ax, title: str = '', subtitle: str = '',
               xlabel: str = '', ylabel: str = ''):
    """Apply DiagBoostTS styling to a matplotlib axis."""
    ax.set_facecolor(PANEL_BG)

    if title:
        ax.set_title(title, fontsize=TITLE_SIZE, fontweight='bold',
                     color=TEXT_PRIMARY, pad=20, loc='left',
                     fontfamily=FONT_FAMILY)

    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes,
                fontsize=SUBTITLE_SIZE, color=TEXT_SECONDARY,
                fontfamily=FONT_FAMILY, va='bottom')

    if xlabel:
        ax.set_xlabel(xlabel, fontsize=LABEL_SIZE, color=TEXT_SECONDARY)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=LABEL_SIZE, color=TEXT_SECONDARY)

    ax.tick_params(colors=TEXT_SECONDARY, which='both')

    for spine in ax.spines.values():
        spine.set_color(BORDER_COLOR)

    return ax


def add_brand_watermark(fig, text='DiagBoostTS'):
    """Add subtle brand watermark to figure."""
    fig.text(0.99, 0.01, text, fontsize=BRAND_SIZE,
             color=TEXT_SECONDARY, alpha=0.4,
             ha='right', va='bottom',
             fontfamily=FONT_FAMILY, style='italic')


def create_figure(nrows=1, ncols=1, figsize=None, title=None):
    """Create a DiagBoostTS-styled figure."""
    apply_diagboost_theme()

    if figsize is None:
        figsize = (14, 5 * nrows)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    fig.set_facecolor(DARK_BG)

    if title:
        fig.suptitle(title, fontsize=TITLE_SIZE + 2, fontweight='bold',
                     color=CYAN, y=0.98, fontfamily=FONT_FAMILY)

    add_brand_watermark(fig)

    return fig, axes


def format_table_colors(val, threshold_low=0.05, threshold_high=0.10):
    """Return color based on p-value thresholds for styled tables."""
    if isinstance(val, (int, float)):
        if val < threshold_low:
            return f'color: {FAIL_COLOR}'
        elif val < threshold_high:
            return f'color: {GOLD}'
        else:
            return f'color: {NEON_GREEN}'
    return f'color: {TEXT_PRIMARY}'
