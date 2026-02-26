"""Architecture Report Generation — The Interpretability Layer.

Generates stunning, Bloomberg-terminal-style model architecture reports.
Every decision DiagBoostTS makes is explained with rich visual formatting.
"""

from datetime import datetime
from typing import Optional, Dict, List, Any
import numpy as np


# ── Color Constants (match theme.py) ────────────────────────────────
CYAN = '#00D4FF'
MAGENTA = '#FF006E'
GOLD = '#FFD700'
NEON_GREEN = '#39FF14'
NEON_ORANGE = '#FF6B35'
ELECTRIC_PURPLE = '#BF40BF'
DARK_BG = '#0D1117'
PANEL_BG = '#161B22'
CARD_BG = '#1C2333'
TEXT_PRIMARY = '#E6EDF3'
TEXT_SECONDARY = '#8B949E'
BORDER_COLOR = '#30363D'
PASS_COLOR = NEON_GREEN
FAIL_COLOR = MAGENTA
WARN_COLOR = GOLD


def _bar(value, max_val=1.0, width=20, fill_color=CYAN, empty_color=BORDER_COLOR):
    """Create an HTML progress bar."""
    pct = min(max(value / max_val, 0), 1.0)
    filled = int(pct * width)
    empty = width - filled
    return (
        f'<span style="font-family:monospace;font-size:13px;">'
        f'<span style="color:{fill_color}">{"█" * filled}</span>'
        f'<span style="color:{empty_color}">{"░" * empty}</span>'
        f' <span style="color:{TEXT_PRIMARY};font-weight:bold">{value:.4f}</span>'
        f'</span>'
    )


def _bar_text(value, max_val=1.0, width=20, fill='█', empty='░'):
    """Create a text-mode progress bar."""
    pct = min(max(value / max_val, 0), 1.0)
    filled = int(pct * width)
    return f"{fill * filled}{empty * (width - filled)} {value:.4f}"


def _badge_html(text, color, bg=None):
    """Create a colored badge."""
    bg = bg or f'{color}22'
    return (
        f'<span style="background:{bg};color:{color};padding:2px 8px;'
        f'border-radius:4px;font-size:11px;font-weight:bold;'
        f'border:1px solid {color}44;font-family:monospace">{text}</span>'
    )


def _metric_card_html(label, value, unit='', color=CYAN, subtitle=''):
    """Create a metric card for the dashboard."""
    return f'''<div style="background:{CARD_BG};border:1px solid {BORDER_COLOR};
        border-radius:8px;padding:12px 16px;text-align:center;min-width:140px;
        border-top:3px solid {color}">
        <div style="color:{TEXT_SECONDARY};font-size:10px;text-transform:uppercase;
            letter-spacing:1px;margin-bottom:4px">{label}</div>
        <div style="color:{color};font-size:22px;font-weight:bold;
            font-family:monospace">{value}{unit}</div>
        {f'<div style="color:{TEXT_SECONDARY};font-size:10px;margin-top:2px">{subtitle}</div>' if subtitle else ''}
    </div>'''


def _section_header_html(number, title, icon=''):
    """Create a styled section header."""
    return f'''<div style="margin:20px 0 12px 0;padding:10px 16px;
        background:linear-gradient(90deg, {PANEL_BG}, {DARK_BG});
        border-left:4px solid {CYAN};border-radius:0 6px 6px 0">
        <span style="color:{GOLD};font-size:11px;font-weight:bold;
            font-family:monospace">PHASE {number}</span>
        <span style="color:{TEXT_PRIMARY};font-size:15px;font-weight:bold;
            margin-left:8px">{icon} {title}</span>
    </div>'''


def _kv_row_html(key, value, color=TEXT_PRIMARY):
    """Key-value row for detail sections."""
    return f'''<div style="display:flex;justify-content:space-between;
        padding:4px 0;border-bottom:1px solid {BORDER_COLOR}22">
        <span style="color:{TEXT_SECONDARY};font-size:12px">{key}</span>
        <span style="color:{color};font-size:12px;font-weight:bold;
            font-family:monospace">{value}</span>
    </div>'''


def _mase_gauge_html(mase):
    """Create a visual gauge for MASE score."""
    if mase < 0.5:
        label, color, emoji = 'EXCEPTIONAL', NEON_GREEN, '🏆'
    elif mase < 0.8:
        label, color, emoji = 'EXCELLENT', CYAN, '⚡'
    elif mase < 1.0:
        label, color, emoji = 'GOOD', GOLD, '✓'
    elif mase < 1.2:
        label, color, emoji = 'FAIR', NEON_ORANGE, '~'
    else:
        label, color, emoji = 'POOR', MAGENTA, '✗'

    improvement = max(0, (1 - mase) * 100)
    gauge_pct = min(max((2 - mase) / 2, 0), 1.0) * 100

    return f'''<div style="background:{CARD_BG};border:1px solid {BORDER_COLOR};
        border-radius:8px;padding:16px;margin:8px 0">
        <div style="display:flex;align-items:center;gap:12px;margin-bottom:8px">
            <span style="font-size:28px">{emoji}</span>
            <div>
                <div style="color:{color};font-size:28px;font-weight:bold;
                    font-family:monospace">{mase:.4f}</div>
                <div style="color:{TEXT_SECONDARY};font-size:11px">
                    Mean Absolute Scaled Error</div>
            </div>
            <div style="margin-left:auto">{_badge_html(label, color)}</div>
        </div>
        <div style="background:{DARK_BG};border-radius:4px;height:8px;overflow:hidden;margin:8px 0">
            <div style="background:linear-gradient(90deg, {MAGENTA}, {GOLD}, {NEON_GREEN});
                height:100%;width:{gauge_pct}%;border-radius:4px;
                transition:width 0.3s"></div>
        </div>
        <div style="display:flex;justify-content:space-between;font-size:10px;color:{TEXT_SECONDARY}">
            <span>2.0 (Poor)</span>
            <span style="color:{GOLD}">1.0 (Naive)</span>
            <span style="color:{NEON_GREEN}">0.0 (Perfect)</span>
        </div>
        {f'<div style="text-align:center;margin-top:8px;color:{NEON_GREEN};font-size:12px;font-weight:bold">▲ Beats naive baseline by {improvement:.1f}%</div>' if mase < 1.0 else ''}
    </div>'''


def _diagnostic_row_html(test_name, p_value, alpha=0.05):
    """Create a diagnostic test result row with PASS/FAIL badge."""
    passed = p_value >= alpha
    color = PASS_COLOR if passed else FAIL_COLOR
    status = '✓ PASS' if passed else '✗ FAIL'
    bar_width = min(p_value / 0.2, 1.0)

    return f'''<div style="display:flex;align-items:center;padding:6px 0;
        border-bottom:1px solid {BORDER_COLOR}22;gap:12px">
        <span style="color:{TEXT_SECONDARY};font-size:12px;width:140px">{test_name}</span>
        <div style="flex:1;background:{DARK_BG};border-radius:3px;height:6px;overflow:hidden">
            <div style="background:{color};height:100%;width:{bar_width*100}%;
                border-radius:3px"></div>
        </div>
        <span style="color:{TEXT_PRIMARY};font-size:12px;font-family:monospace;
            width:60px;text-align:right">{p_value:.4f}</span>
        {_badge_html(status, color)}
    </div>'''


def _model_dna_html(transform, frac_d, fourier_k, n_features, n_models, 
                     ensemble_method, uncertainty, mase):
    """Create a visual 'Model DNA' fingerprint — one-line summary."""
    chips = []
    
    # Transform chip
    t_color = CYAN if transform != 'none' else TEXT_SECONDARY
    chips.append(_badge_html(f'📐 {transform.upper()}', t_color))
    
    # Differencing
    if frac_d > 0:
        chips.append(_badge_html(f'∂ d={frac_d:.2f}', ELECTRIC_PURPLE))
    
    # Fourier
    if fourier_k > 0:
        chips.append(_badge_html(f'〰 K={fourier_k}', GOLD))
    
    # Features
    chips.append(_badge_html(f'📊 {n_features} features', CYAN))
    
    # Ensemble
    e_label = f'🔗 {n_models} model{"s" if n_models > 1 else ""}'
    chips.append(_badge_html(e_label, MAGENTA))
    
    # Uncertainty
    chips.append(_badge_html(f'📏 {uncertainty.upper()}', ELECTRIC_PURPLE))
    
    # MASE
    m_color = NEON_GREEN if mase < 0.8 else (GOLD if mase < 1.0 else MAGENTA)
    chips.append(_badge_html(f'MASE {mase:.3f}', m_color))

    return f'''<div style="background:{CARD_BG};border:1px solid {BORDER_COLOR};
        border-radius:8px;padding:12px 16px;margin:12px 0;
        display:flex;flex-wrap:wrap;gap:8px;align-items:center">
        <span style="color:{TEXT_SECONDARY};font-size:11px;font-weight:bold;
            text-transform:uppercase;letter-spacing:1px;margin-right:8px">
            Model DNA</span>
        {''.join(chips)}
    </div>'''


class ArchitectureReport:
    """Generates stunning model architecture reports.

    Bloomberg-terminal-style reports that explain every modeling decision
    with rich visual formatting for both terminal and Jupyter display.
    """

    def __init__(self):
        self.sections = {}
        self.timestamp = datetime.now()

    # ── Setters (same API) ──────────────────────────────────────────

    def set_series_profile(self, profile: Dict[str, Any]):
        self.sections['series_profile'] = profile

    def set_preprocessing(self, transform_name: str, transform_params: Dict[str, Any],
                         frac_d: float):
        self.sections['preprocessing'] = {
            'transform_name': transform_name,
            'transform_params': transform_params,
            'frac_d': frac_d
        }

    def set_features(self, fourier_k: int, selected_lags, 
                    selected_exog, discovered_features):
        if isinstance(selected_lags, dict):
            selected_lags = list(selected_lags.keys())
        if isinstance(selected_exog, dict):
            selected_exog = list(selected_exog.keys())
        self.sections['features'] = {
            'fourier_k': fourier_k,
            'selected_lags': list(selected_lags) if selected_lags else [],
            'selected_exog': list(selected_exog) if selected_exog else [],
            'discovered_features': discovered_features or {}
        }

    def set_iterations(self, residual_grid):
        self.sections['iterations'] = residual_grid

    def set_ensemble(self, method: str, weights: Dict[str, float],
                    residual_correlation: Optional[float],
                    mcs_models: Optional[List[str]]):
        self.sections['ensemble'] = {
            'method': method, 'weights': weights,
            'residual_correlation': residual_correlation,
            'mcs_models': mcs_models or []
        }

    def set_uncertainty(self, method: str, coverage_check: Dict[str, Any],
                       avg_interval_width: float):
        self.sections['uncertainty'] = {
            'method': method, 'coverage_check': coverage_check or {},
            'avg_interval_width': avg_interval_width
        }

    def set_performance(self, rmse: float, mae: float, mase: float):
        self.sections['performance'] = {'rmse': rmse, 'mae': mae, 'mase': mase}

    # ── Plain Text Report ───────────────────────────────────────────

    def generate(self) -> str:
        """Generate formatted plain-text report."""
        W = 78
        lines = []
        
        lines.append('')
        lines.append(f'  ╔{"═" * (W-4)}╗')
        lines.append(f'  ║{"DiagBoostTS MODEL ARCHITECTURE REPORT":^{W-4}}║')
        lines.append(f'  ║{"Iterative Diagnostic Boosting for Time Series":^{W-4}}║')
        lines.append(f'  ╚{"═" * (W-4)}╝')
        lines.append(f'{"Generated: " + self.timestamp.strftime("%Y-%m-%d %H:%M:%S"):>{W}}')
        lines.append('')

        # Model DNA (text version)
        if 'performance' in self.sections:
            perf = self.sections['performance']
            prep = self.sections.get('preprocessing', {})
            feat = self.sections.get('features', {})
            ens = self.sections.get('ensemble', {})
            unc = self.sections.get('uncertainty', {})
            dna_parts = [
                f"[{prep.get('transform_name', 'none').upper()}]",
                f"[K={feat.get('fourier_k', 0)}]",
                f"[{len(feat.get('selected_lags', []))} feats]",
                f"[{len(ens.get('weights', {}))} model(s)]",
                f"[{ens.get('method', '?').upper()}]",
                f"[MASE={perf.get('mase', 0):.3f}]"
            ]
            lines.append(f"  MODEL DNA: {' → '.join(dna_parts)}")
            lines.append(f"  {'─' * (W - 4)}")
            lines.append('')

        # 1. Series Profile
        if 'series_profile' in self.sections:
            lines.extend(self._text_series_profile())

        # 2. Preprocessing
        if 'preprocessing' in self.sections:
            lines.extend(self._text_preprocessing())

        # 3. Features
        if 'features' in self.sections:
            lines.extend(self._text_features())

        # 4. Iterations
        if 'iterations' in self.sections:
            lines.extend(self._text_iterations())

        # 5. Ensemble
        if 'ensemble' in self.sections:
            lines.extend(self._text_ensemble())

        # 6. Uncertainty
        if 'uncertainty' in self.sections:
            lines.extend(self._text_uncertainty())

        # 7. Performance
        if 'performance' in self.sections:
            lines.extend(self._text_performance())

        lines.append('')
        lines.append(f'  ╔{"═" * (W-4)}╗')
        lines.append(f'  ║{"End of Report":^{W-4}}║')
        lines.append(f'  ╚{"═" * (W-4)}╝')
        lines.append('')
        return '\n'.join(lines)

    def _text_section(self, num, title):
        W = 78
        return [
            '',
            f'  ┌─{"─" * (W-6)}─┐',
            f'  │  PHASE {num} │ {title:<{W-16}}│',
            f'  └─{"─" * (W-6)}─┘',
        ]

    def _text_series_profile(self):
        lines = self._text_section(0, 'SERIES PROFILE')
        p = self.sections['series_profile']
        
        def strength_label(v):
            if v > 0.7: return f'{v:.3f}  ■■■■■  STRONG'
            elif v > 0.3: return f'{v:.3f}  ■■■░░  MODERATE'
            else: return f'{v:.3f}  ■░░░░  WEAK'
        
        lines.append(f'    Observations:       {p.get("n", "N/A")}')
        lines.append(f'    Frequency:          {p.get("freq", "N/A")}')
        lines.append(f'    Mean / Std:         {p.get("mean", 0):.2f} ± {p.get("std", 0):.2f}')
        lines.append(f'    Range:              [{p.get("min", 0):.2f}, {p.get("max", 0):.2f}]')
        lines.append(f'    Missing:            {p.get("missing_pct", 0):.1f}%')
        lines.append(f'    Trend Strength:     {strength_label(p.get("trend_strength", 0))}')
        lines.append(f'    Seasonal Strength:  {strength_label(p.get("seasonal_strength", 0))}')
        stat = p.get('stationarity', 'Unknown')
        marker = '✓' if 'stationary' in str(stat).lower() and 'non' not in str(stat).lower() else '✗'
        lines.append(f'    Stationarity:       {marker}  {stat}')
        return lines

    def _text_preprocessing(self):
        lines = self._text_section(1, 'PREPROCESSING & TRANSFORMATION')
        p = self.sections['preprocessing']
        t = p.get('transform_name', 'none').upper()
        lines.append(f'    Transform:          {t}')
        lines.append(f'    Parameters:         {p.get("transform_params", {})}')
        lines.append(f'    Frac. Differencing: d = {p.get("frac_d", 0):.4f}')
        return lines

    def _text_features(self):
        lines = self._text_section(2, 'FEATURE ENGINEERING')
        f = self.sections['features']
        k = f.get('fourier_k', 0)
        lags = f.get('selected_lags', [])
        exog = f.get('selected_exog', [])
        lines.append(f'    Fourier Terms:      K = {k} ({k*2} sine/cosine pairs)')
        lines.append(f'    AR Lags Selected:   {len(lags)} → {lags[:8]}{"..." if len(lags) > 8 else ""}')
        lines.append(f'    Exogenous Vars:     {len(exog) if exog else "None"}')
        return lines

    def _text_iterations(self):
        lines = self._text_section('4-6', 'ITERATIVE DIAGNOSTIC-CORRECTION LOOP')
        iters = self.sections['iterations']
        try:
            if hasattr(iters, 'shape') and len(iters) > 0:
                n = len(iters)
                rmse_start = iters.iloc[0].get('RMSE', iters.iloc[0].get('rmse', 0))
                rmse_end = iters.iloc[-1].get('RMSE', iters.iloc[-1].get('rmse', 0))
                imp = ((rmse_start - rmse_end) / rmse_start * 100) if rmse_start > 0 else 0
                lines.append(f'    Total Iterations:   {n}')
                lines.append(f'    RMSE Start → End:   {rmse_start:.4f} → {rmse_end:.4f}  ({imp:+.1f}%)')
                
                # Mini table
                lines.append('')
                lines.append(f'    {"Iter":>4}  {"Window":<10}  {"Model":<8}  {"RMSE":>9}  {"MASE":>7}  {"Action":<24}')
                lines.append(f'    {"─"*4}  {"─"*10}  {"─"*8}  {"─"*9}  {"─"*7}  {"─"*24}')
                for _, row in iters.head(8).iterrows():
                    it = row.get('Iter', row.get('iteration', ''))
                    win = str(row.get('Window', row.get('window_type', '')))[:10]
                    mdl = str(row.get('Model', row.get('model', '')))[:8]
                    rmse = row.get('RMSE', row.get('rmse', 0))
                    mase = row.get('MASE', row.get('mase', 0))
                    act = str(row.get('Action', row.get('action', '')))[:24]
                    lines.append(f'    {str(it):>4}  {win:<10}  {mdl:<8}  {rmse:>9.4f}  {mase:>7.4f}  {act:<24}')
                if len(iters) > 8:
                    lines.append(f'    ... ({len(iters) - 8} more iterations)')
            else:
                lines.append('    No diagnostic iterations recorded.')
        except Exception as e:
            lines.append(f'    (Iteration data unavailable: {str(e)[:50]})')
        return lines

    def _text_ensemble(self):
        lines = self._text_section(7, 'ENSEMBLE COMPOSITION')
        e = self.sections['ensemble']
        lines.append(f'    Method:             {e.get("method", "?").upper()}')
        weights = e.get('weights', {})
        for name, w in sorted(weights.items(), key=lambda x: -x[1]):
            bar = '█' * int(w * 30) + '░' * (30 - int(w * 30))
            lines.append(f'    {name:>12}:  {w:.4f}  {bar}')
        corr = e.get('residual_correlation')
        if corr is not None:
            lines.append(f'    Residual Corr:      {corr:.4f}')
        mcs = e.get('mcs_models', [])
        if mcs:
            lines.append(f'    Confidence Set:     {", ".join(mcs)}')
        return lines

    def _text_uncertainty(self):
        lines = self._text_section(8, 'UNCERTAINTY QUANTIFICATION')
        u = self.sections['uncertainty']
        lines.append(f'    Method:             {u.get("method", "?").upper()}')
        lines.append(f'    Avg PI Width (95%): {u.get("avg_interval_width", 0):.4f}')
        cov = u.get('coverage_check', {})
        if cov:
            lines.append(f'    Coverage 80%:       {cov.get("coverage_80", 0):.1%}')
            lines.append(f'    Coverage 95%:       {cov.get("coverage_95", 0):.1%}')
        return lines

    def _text_performance(self):
        lines = self._text_section(10, 'FINAL PERFORMANCE')
        p = self.sections['performance']
        mase = p.get('mase', 0)
        
        # MASE gauge in text
        if mase < 0.5: rating = '★★★★★  EXCEPTIONAL'
        elif mase < 0.8: rating = '★★★★☆  EXCELLENT'
        elif mase < 1.0: rating = '★★★☆☆  GOOD'
        elif mase < 1.2: rating = '★★☆☆☆  FAIR'
        else: rating = '★☆☆☆☆  NEEDS IMPROVEMENT'
        
        lines.append(f'    RMSE:               {p.get("rmse", 0):.6f}')
        lines.append(f'    MAE:                {p.get("mae", 0):.6f}')
        lines.append(f'    MASE:               {mase:.4f}    {rating}')
        if mase < 1.0:
            imp = (1 - mase) * 100
            lines.append(f'    vs Naive:           ▲ {imp:.1f}% better than seasonal naive')
        lines.append('')
        
        # Visual gauge
        gauge_pos = int(min(max((2 - mase) / 2, 0), 1.0) * 40)
        gauge = '░' * 40
        gauge = gauge[:gauge_pos] + '◆' + gauge[gauge_pos+1:]
        lines.append(f'    Poor ░░░░░░░░░░│░░░░░░░░░░│░░░░░░░░░░░░░░░░░░░░ Perfect')
        lines.append(f'         {gauge}')
        lines.append(f'         2.0       1.0 (naive) 0.0')
        return lines

    # ── HTML Report (Jupyter) ───────────────────────────────────────

    def generate_html(self) -> str:
        """Generate a rich HTML report for Jupyter notebooks."""
        parts = []
        
        # Container
        parts.append(f'''<div style="background:{DARK_BG};color:{TEXT_PRIMARY};
            font-family:'SF Mono','Fira Code','Cascadia Code',monospace;
            padding:24px;border-radius:12px;max-width:800px;
            border:1px solid {BORDER_COLOR};margin:12px 0">''')
        
        # Header
        parts.append(f'''<div style="text-align:center;margin-bottom:20px">
            <div style="font-size:10px;color:{TEXT_SECONDARY};text-transform:uppercase;
                letter-spacing:3px;margin-bottom:4px">Iterative Diagnostic Boosting</div>
            <div style="font-size:24px;font-weight:bold;
                background:linear-gradient(90deg, {CYAN}, {MAGENTA});
                -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                background-clip:text">DiagBoostTS</div>
            <div style="font-size:11px;color:{TEXT_SECONDARY};margin-top:4px">
                Model Architecture Report · {self.timestamp.strftime("%Y-%m-%d %H:%M")}</div>
        </div>''')
        
        # Model DNA
        if all(k in self.sections for k in ['preprocessing', 'features', 'ensemble', 'performance']):
            prep = self.sections['preprocessing']
            feat = self.sections['features']
            ens = self.sections['ensemble']
            perf = self.sections['performance']
            unc = self.sections.get('uncertainty', {})
            parts.append(_model_dna_html(
                prep.get('transform_name', 'none'),
                prep.get('frac_d', 0),
                feat.get('fourier_k', 0),
                len(feat.get('selected_lags', [])),
                len(ens.get('weights', {})),
                ens.get('method', '?'),
                unc.get('method', 'conformal'),
                perf.get('mase', 0)
            ))

        # Metric cards row
        if 'performance' in self.sections:
            p = self.sections['performance']
            parts.append(f'<div style="display:flex;gap:12px;margin:16px 0;flex-wrap:wrap">')
            parts.append(_metric_card_html('RMSE', f'{p["rmse"]:.4f}', '', CYAN, 'Root Mean Squared Error'))
            parts.append(_metric_card_html('MAE', f'{p["mae"]:.4f}', '', GOLD, 'Mean Absolute Error'))
            
            mase = p['mase']
            m_color = NEON_GREEN if mase < 0.8 else (GOLD if mase < 1.0 else MAGENTA)
            m_sub = f'{"▲" if mase < 1 else "▼"} {abs(1-mase)*100:.1f}% vs naive'
            parts.append(_metric_card_html('MASE', f'{mase:.4f}', '', m_color, m_sub))
            
            # Iterations count
            n_iters = 0
            if 'iterations' in self.sections:
                iters = self.sections['iterations']
                n_iters = len(iters) if hasattr(iters, '__len__') else 0
            parts.append(_metric_card_html('Iterations', str(n_iters), '', ELECTRIC_PURPLE, 'Diagnostic Loops'))
            parts.append('</div>')

        # 1. Series Profile
        if 'series_profile' in self.sections:
            parts.append(self._html_series_profile())

        # 2. Preprocessing
        if 'preprocessing' in self.sections:
            parts.append(self._html_preprocessing())

        # 3. Features
        if 'features' in self.sections:
            parts.append(self._html_features())

        # 4-6. Iterations
        if 'iterations' in self.sections:
            parts.append(self._html_iterations())

        # 7. Ensemble
        if 'ensemble' in self.sections:
            parts.append(self._html_ensemble())

        # 8. Uncertainty
        if 'uncertainty' in self.sections:
            parts.append(self._html_uncertainty())

        # MASE Gauge
        if 'performance' in self.sections:
            parts.append(_section_header_html(10, 'PERFORMANCE ASSESSMENT', '🎯'))
            parts.append(_mase_gauge_html(self.sections['performance']['mase']))

        # Footer
        parts.append(f'''<div style="text-align:center;margin-top:20px;padding-top:16px;
            border-top:1px solid {BORDER_COLOR}">
            <span style="color:{TEXT_SECONDARY};font-size:10px">
                Generated by </span>
            <span style="color:{CYAN};font-size:10px;font-weight:bold">
                DiagBoostTS v1.0.0</span>
            <span style="color:{TEXT_SECONDARY};font-size:10px">
                 · Daniel Regalado</span>
        </div>''')
        
        parts.append('</div>')
        return '\n'.join(parts)

    def _html_series_profile(self):
        parts = []
        parts.append(_section_header_html(0, 'SERIES PROFILE', '📊'))
        p = self.sections['series_profile']
        
        parts.append(f'<div style="background:{CARD_BG};border:1px solid {BORDER_COLOR};border-radius:8px;padding:14px;margin:8px 0">')
        parts.append(_kv_row_html('Observations', f'{p.get("n", "N/A")}'))
        parts.append(_kv_row_html('Frequency', f'{p.get("freq", "N/A")}'))
        parts.append(_kv_row_html('Mean ± Std', f'{p.get("mean", 0):.2f} ± {p.get("std", 0):.2f}'))
        parts.append(_kv_row_html('Range', f'[{p.get("min", 0):.2f}, {p.get("max", 0):.2f}]'))
        parts.append(_kv_row_html('Missing', f'{p.get("missing_pct", 0):.1f}%'))
        
        # Trend/Seasonal bars
        trend = p.get('trend_strength', 0)
        seasonal = p.get('seasonal_strength', 0)
        t_color = NEON_GREEN if trend > 0.7 else (GOLD if trend > 0.3 else TEXT_SECONDARY)
        s_color = NEON_GREEN if seasonal > 0.7 else (GOLD if seasonal > 0.3 else TEXT_SECONDARY)
        parts.append(f'<div style="padding:4px 0;border-bottom:1px solid {BORDER_COLOR}22;display:flex;justify-content:space-between;align-items:center"><span style="color:{TEXT_SECONDARY};font-size:12px">Trend Strength</span>{_bar(trend, 1.0, 15, t_color)}</div>')
        parts.append(f'<div style="padding:4px 0;border-bottom:1px solid {BORDER_COLOR}22;display:flex;justify-content:space-between;align-items:center"><span style="color:{TEXT_SECONDARY};font-size:12px">Seasonal Strength</span>{_bar(seasonal, 1.0, 15, s_color)}</div>')
        
        # Stationarity badge
        stat = str(p.get('stationarity', 'Unknown'))
        is_stat = 'stationary' in stat.lower() and 'non' not in stat.lower()
        stat_badge = _badge_html('✓ STATIONARY', NEON_GREEN) if is_stat else _badge_html('✗ NON-STATIONARY', MAGENTA)
        parts.append(f'<div style="padding:6px 0;display:flex;justify-content:space-between;align-items:center"><span style="color:{TEXT_SECONDARY};font-size:12px">Stationarity</span>{stat_badge}</div>')
        
        parts.append('</div>')
        return '\n'.join(parts)

    def _html_preprocessing(self):
        parts = []
        parts.append(_section_header_html(1, 'PREPROCESSING & TRANSFORMATION', '⚙'))
        p = self.sections['preprocessing']
        t = p.get('transform_name', 'none')
        
        parts.append(f'<div style="background:{CARD_BG};border:1px solid {BORDER_COLOR};border-radius:8px;padding:14px;margin:8px 0">')
        
        t_color = CYAN if t != 'none' else TEXT_SECONDARY
        parts.append(f'<div style="display:flex;align-items:center;gap:12px;margin-bottom:8px">')
        parts.append(f'<span style="font-size:24px">{"📐" if t != "none" else "➖"}</span>')
        parts.append(f'<div><div style="color:{t_color};font-size:18px;font-weight:bold">{t.upper()}</div>')
        parts.append(f'<div style="color:{TEXT_SECONDARY};font-size:11px">Variance Stabilization Transform</div></div></div>')
        
        parts.append(_kv_row_html('Parameters', str(p.get('transform_params', {}))))
        frac_d = p.get('frac_d', 0)
        d_badge = _badge_html(f'd = {frac_d:.4f}', ELECTRIC_PURPLE if frac_d > 0 else TEXT_SECONDARY)
        parts.append(f'<div style="padding:4px 0;display:flex;justify-content:space-between;align-items:center"><span style="color:{TEXT_SECONDARY};font-size:12px">Fractional Differencing</span>{d_badge}</div>')
        
        parts.append('</div>')
        return '\n'.join(parts)

    def _html_features(self):
        parts = []
        parts.append(_section_header_html(2, 'FEATURE ENGINEERING', '🔧'))
        f = self.sections['features']
        
        parts.append(f'<div style="background:{CARD_BG};border:1px solid {BORDER_COLOR};border-radius:8px;padding:14px;margin:8px 0">')
        
        k = f.get('fourier_k', 0)
        lags = f.get('selected_lags', [])
        exog = f.get('selected_exog', [])
        
        parts.append(f'<div style="display:flex;gap:12px;margin-bottom:12px;flex-wrap:wrap">')
        parts.append(f'''<div style="background:{DARK_BG};border:1px solid {GOLD}44;border-radius:6px;padding:8px 14px;text-align:center">
            <div style="color:{GOLD};font-size:20px;font-weight:bold">{k}</div>
            <div style="color:{TEXT_SECONDARY};font-size:10px">Fourier Pairs</div></div>''')
        parts.append(f'''<div style="background:{DARK_BG};border:1px solid {CYAN}44;border-radius:6px;padding:8px 14px;text-align:center">
            <div style="color:{CYAN};font-size:20px;font-weight:bold">{len(lags)}</div>
            <div style="color:{TEXT_SECONDARY};font-size:10px">AR Lags</div></div>''')
        parts.append(f'''<div style="background:{DARK_BG};border:1px solid {MAGENTA}44;border-radius:6px;padding:8px 14px;text-align:center">
            <div style="color:{MAGENTA};font-size:20px;font-weight:bold">{len(exog)}</div>
            <div style="color:{TEXT_SECONDARY};font-size:10px">Exogenous</div></div>''')
        parts.append('</div>')
        
        if lags:
            lag_chips = ' '.join([_badge_html(str(l), CYAN) for l in lags[:10]])
            if len(lags) > 10:
                lag_chips += f' <span style="color:{TEXT_SECONDARY}">+{len(lags)-10} more</span>'
            parts.append(f'<div style="margin-top:8px"><span style="color:{TEXT_SECONDARY};font-size:11px">Selected Lags: </span>{lag_chips}</div>')
        
        parts.append('</div>')
        return '\n'.join(parts)

    def _html_iterations(self):
        parts = []
        parts.append(_section_header_html('4-6', 'DIAGNOSTIC-CORRECTION LOOP', '🔄'))
        iters = self.sections['iterations']
        
        parts.append(f'<div style="background:{CARD_BG};border:1px solid {BORDER_COLOR};border-radius:8px;padding:14px;margin:8px 0;overflow-x:auto">')
        
        try:
            if hasattr(iters, 'shape') and len(iters) > 0:
                # Table header
                parts.append(f'''<table style="width:100%;border-collapse:collapse;font-size:11px">
                    <thead><tr style="border-bottom:2px solid {BORDER_COLOR}">
                    <th style="padding:6px 8px;text-align:left;color:{GOLD}">Iter</th>
                    <th style="padding:6px 8px;text-align:left;color:{GOLD}">Window</th>
                    <th style="padding:6px 8px;text-align:left;color:{GOLD}">Model</th>
                    <th style="padding:6px 8px;text-align:right;color:{GOLD}">RMSE</th>
                    <th style="padding:6px 8px;text-align:right;color:{GOLD}">MASE</th>
                    <th style="padding:6px 8px;text-align:center;color:{GOLD}">LB</th>
                    <th style="padding:6px 8px;text-align:center;color:{GOLD}">SW</th>
                    <th style="padding:6px 8px;text-align:center;color:{GOLD}">BP</th>
                    <th style="padding:6px 8px;text-align:left;color:{GOLD}">Action</th>
                    </tr></thead><tbody>''')
                
                for idx, row in iters.head(10).iterrows():
                    it = row.get('Iter', row.get('iteration', idx))
                    win = row.get('Window', row.get('window_type', ''))
                    mdl = row.get('Model', row.get('model', ''))
                    rmse = row.get('RMSE', row.get('rmse', 0))
                    mase = row.get('MASE', row.get('mase', 0))
                    lb = row.get('LB_p', row.get('ljungbox_pval', None))
                    sw = row.get('SW_p', row.get('shapiro_pval', None))
                    bp = row.get('BP_p', row.get('breusch_pagan_pval', None))
                    act = row.get('Action', row.get('action', ''))
                    
                    def pval_dot(pv, alpha=0.05):
                        if pv is None: return ''
                        c = NEON_GREEN if pv >= alpha else MAGENTA
                        return f'<span style="color:{c}">●</span> <span style="color:{TEXT_SECONDARY}">{pv:.3f}</span>'
                    
                    parts.append(f'''<tr style="border-bottom:1px solid {BORDER_COLOR}22">
                        <td style="padding:5px 8px;color:{TEXT_PRIMARY}">{it}</td>
                        <td style="padding:5px 8px;color:{TEXT_SECONDARY}">{win}</td>
                        <td style="padding:5px 8px;color:{CYAN}">{mdl}</td>
                        <td style="padding:5px 8px;text-align:right;color:{TEXT_PRIMARY}">{rmse:.4f}</td>
                        <td style="padding:5px 8px;text-align:right;color:{TEXT_PRIMARY}">{mase:.4f}</td>
                        <td style="padding:5px 8px;text-align:center">{pval_dot(lb)}</td>
                        <td style="padding:5px 8px;text-align:center">{pval_dot(sw)}</td>
                        <td style="padding:5px 8px;text-align:center">{pval_dot(bp)}</td>
                        <td style="padding:5px 8px;color:{NEON_ORANGE};font-size:10px">{act}</td>
                    </tr>''')
                
                parts.append('</tbody></table>')
                if len(iters) > 10:
                    parts.append(f'<div style="color:{TEXT_SECONDARY};font-size:10px;text-align:center;margin-top:6px">... and {len(iters)-10} more iterations</div>')
            else:
                parts.append(f'<div style="color:{TEXT_SECONDARY};text-align:center;padding:12px">No diagnostic iterations recorded — model converged immediately.</div>')
        except Exception as e:
            parts.append(f'<div style="color:{TEXT_SECONDARY}">Iteration data unavailable: {str(e)[:60]}</div>')
        
        parts.append('</div>')
        return '\n'.join(parts)

    def _html_ensemble(self):
        parts = []
        parts.append(_section_header_html(7, 'ENSEMBLE COMPOSITION', '🔗'))
        e = self.sections['ensemble']
        
        parts.append(f'<div style="background:{CARD_BG};border:1px solid {BORDER_COLOR};border-radius:8px;padding:14px;margin:8px 0">')
        
        method = e.get('method', '?')
        parts.append(f'<div style="margin-bottom:12px">{_badge_html(method.upper(), GOLD)}</div>')
        
        weights = e.get('weights', {})
        model_colors = {'sarimax': CYAN, 'prophet': MAGENTA, 'bsts': ELECTRIC_PURPLE}
        
        for name, w in sorted(weights.items(), key=lambda x: -x[1]):
            color = model_colors.get(name.lower(), CYAN)
            pct = w * 100
            parts.append(f'''<div style="margin:6px 0">
                <div style="display:flex;justify-content:space-between;margin-bottom:2px">
                    <span style="color:{color};font-weight:bold;font-size:12px">{name.upper()}</span>
                    <span style="color:{TEXT_PRIMARY};font-size:12px">{w:.4f} ({pct:.1f}%)</span>
                </div>
                <div style="background:{DARK_BG};border-radius:3px;height:8px;overflow:hidden">
                    <div style="background:{color};height:100%;width:{pct}%;border-radius:3px"></div>
                </div>
            </div>''')
        
        corr = e.get('residual_correlation')
        if corr is not None:
            c_color = NEON_GREEN if corr < 0.3 else (GOLD if corr < 0.6 else MAGENTA)
            parts.append(f'<div style="margin-top:10px">{_kv_row_html("Residual Correlation", f"{corr:.4f}", c_color)}</div>')
        
        mcs = e.get('mcs_models', [])
        if mcs:
            mcs_chips = ' '.join([_badge_html(m, CYAN) for m in mcs])
            parts.append(f'<div style="margin-top:8px"><span style="color:{TEXT_SECONDARY};font-size:11px">Model Confidence Set: </span>{mcs_chips}</div>')
        
        parts.append('</div>')
        return '\n'.join(parts)

    def _html_uncertainty(self):
        parts = []
        parts.append(_section_header_html(8, 'UNCERTAINTY QUANTIFICATION', '📏'))
        u = self.sections['uncertainty']
        
        parts.append(f'<div style="background:{CARD_BG};border:1px solid {BORDER_COLOR};border-radius:8px;padding:14px;margin:8px 0">')
        
        method = u.get('method', '?')
        parts.append(f'<div style="margin-bottom:8px">{_badge_html(method.upper(), ELECTRIC_PURPLE)}</div>')
        parts.append(_kv_row_html('Avg Interval Width (95%)', f'{u.get("avg_interval_width", 0):.4f}'))
        
        cov = u.get('coverage_check', {})
        if cov:
            parts.append(_kv_row_html('Coverage 80%', f'{cov.get("coverage_80", 0):.1%}'))
            parts.append(_kv_row_html('Coverage 95%', f'{cov.get("coverage_95", 0):.1%}'))
        
        parts.append('</div>')
        return '\n'.join(parts)

    # ── Jupyter Integration ─────────────────────────────────────────

    def _repr_html_(self):
        """Auto-render in Jupyter."""
        return self.generate_html()
