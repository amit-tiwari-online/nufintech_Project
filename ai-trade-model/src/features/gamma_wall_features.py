"""
Gamma and Wall Features - Complete Edition
===========================================

This module builds comprehensive gamma-structure and option-wall features
from ALL available gamma/wall columns (30 total).

All columns are pre-lagged by 1 period to prevent data leakage.

Features include:
- GEX (Gamma Exposure) metrics
- Gamma flip strike indicators
- Call/Put wall positions and strength
- Compression and expansion metrics
- Zone classifications
- Ratios and interactions
"""

import numpy as np
import pandas as pd

from ..config import GAMMA_WALL_COLS, TOP_Q, EPS
from .transformations import _quantile_onehots, _safe_div_num


def _build_gamma_wall_features(feats: pd.DataFrame, raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build comprehensive gamma and wall features from all 30 gamma/wall columns.

    All columns are already lagged by 1 period (no lookahead bias).

    Feature groups:
    1. GEX features (3 columns)
    2. Gamma flip features (9 columns)
    3. Call wall features (9 columns)
    4. Put wall features (9 columns)
    5. Compression/expansion features (5 columns)
    6. Derived ratios and interactions

    Args:
        feats: Current feature DataFrame
        raw_df: Raw DataFrame containing gamma/wall columns (pre-lagged)

    Returns:
        Feature DataFrame with added gamma/wall features
    """

    # ==================== 1. GEX FEATURES ====================
    # Net gamma exposure and standardized versions
    if 'net_gex' in raw_df.columns:
        feats['net_gex'] = raw_df['net_gex'].fillna(0)
        feats['z20_net_gex'] = raw_df['z20_net_gex'].fillna(0)  # Z-score normalized
        feats['neutral_gex'] = raw_df['neutral_gex'].fillna(0)

        # GEX regime (positive vs negative gamma)
        feats['gex_positive'] = (feats['net_gex'] > 0).astype(int)
        feats['gex_negative'] = (feats['net_gex'] < 0).astype(int)

        # GEX strength (absolute value)
        feats['gex_abs'] = feats['net_gex'].abs()

    # ==================== 2. GAMMA FLIP FEATURES ====================
    # Gamma flip strike: where dealers switch from long to short gamma
    if 'gamma_flip_strike_perc' in raw_df.columns:
        # Core gamma flip metrics
        feats['gamma_flip_strike'] = raw_df['gamma_flip_strike'].fillna(0)
        feats['gamma_flip_strike_perc'] = raw_df['gamma_flip_strike_perc'].fillna(0)
        feats['gamma_flip_strike_perc_exp_mean'] = raw_df['gamma_flip_strike_perc_exp_mean'].fillna(0)

        # Historical context
        feats['gamma_flip_low_vs_hist'] = raw_df['gamma_flip_strike_low_vs_hist'].fillna(0)
        feats['gamma_flip_high_vs_hist'] = raw_df['gamma_flip_strike_high_vs_hist'].fillna(0)
        feats['gamma_flip_not_near'] = raw_df['gamma_flip_strike_not_near'].fillna(0)

        # Percentage distance from current price
        feats['perc_gamma_flip'] = raw_df['perc_gamma_flip_strike'].fillna(0)

        # Gamma flip oscillator (normalized, similar to old gamma_osc)
        g = feats['gamma_flip_strike_perc']
        g_mean = g.rolling(100, min_periods=5).mean()
        g_std = g.rolling(100, min_periods=5).std().replace(0, np.nan).fillna(1.0)
        feats['gamma_osc'] = np.tanh((g - g_mean) / (g_std + EPS))
        feats['gamma_dir'] = np.sign(feats['gamma_osc'].diff().fillna(0))

    # ==================== 3. CALL WALL FEATURES ====================
    # Maximum call wall: resistance level where dealers sell calls
    if 'max_call_wall_strike_perc' in raw_df.columns:
        # Core call wall metrics
        feats['call_wall_strike'] = raw_df['max_call_wall_strike'].fillna(0)
        feats['call_wall_strike_perc'] = raw_df['max_call_wall_strike_perc'].fillna(0)
        feats['call_wall_strike_perc_exp_mean'] = raw_df['max_call_wall_strike_perc_exp_mean'].fillna(0)

        # Historical context
        feats['call_wall_low_vs_hist'] = raw_df['max_call_wall_strike_low_vs_hist'].fillna(0)
        feats['call_wall_high_vs_hist'] = raw_df['max_call_wall_strike_high_vs_hist'].fillna(0)
        feats['call_wall_not_near'] = raw_df['max_call_wall_strike_not_near'].fillna(0)

        # Percentage distance from current price
        feats['perc_call_wall'] = raw_df['perc_max_call_wall_strike'].fillna(0)

    # ==================== 4. PUT WALL FEATURES ====================
    # Minimum put wall: support level where dealers buy puts
    if 'min_put_wall_strike_perc' in raw_df.columns:
        # Core put wall metrics
        feats['put_wall_strike'] = raw_df['min_put_wall_strike'].fillna(0)
        feats['put_wall_strike_perc'] = raw_df['min_put_wall_strike_perc'].fillna(0)
        feats['put_wall_strike_perc_exp_mean'] = raw_df['min_put_wall_strike_perc_exp_mean'].fillna(0)

        # Historical context
        feats['put_wall_low_vs_hist'] = raw_df['min_put_wall_strike_low_vs_hist'].fillna(0)
        feats['put_wall_high_vs_hist'] = raw_df['min_put_wall_strike_high_vs_hist'].fillna(0)
        feats['put_wall_not_near'] = raw_df['min_put_wall_strike_not_near'].fillna(0)

        # Percentage distance from current price
        feats['perc_put_wall'] = raw_df['perc_min_put_wall_strike'].fillna(0)

    # ==================== 5. COMPRESSION/EXPANSION FEATURES ====================
    # Market structure metrics
    if 'wall_to_wall_compression' in raw_df.columns:
        feats['neutral_zone'] = raw_df['neutral_zone'].fillna(0)
        feats['call_wall_compression'] = raw_df['call_wall_compression'].fillna(0)
        feats['put_wall_compression'] = raw_df['put_wall_compression'].fillna(0)
        feats['short_gamma_expansion'] = raw_df['short_gamma_expansion'].fillna(0)
        feats['gamma_valley'] = raw_df['gamma_valley'].fillna(0)
        feats['wall_to_wall_compression'] = raw_df['wall_to_wall_compression'].fillna(0)

        # Total compression (call + put)
        feats['total_wall_compression'] = feats['call_wall_compression'] + feats['put_wall_compression']

        # Compression asymmetry (call vs put)
        feats['wall_compression_asymmetry'] = feats['call_wall_compression'] - feats['put_wall_compression']

    # ==================== 6. DERIVED RATIOS AND INTERACTIONS ====================
    # Wall spread (distance from put to call wall)
    if 'perc_call_wall' in feats.columns and 'perc_put_wall' in feats.columns:
        feats['wall_spread'] = feats['perc_call_wall'] - feats['perc_put_wall']
        feats['wall_spread_abs'] = feats['wall_spread'].abs()

        # Wall symmetry (is price centered between walls?)
        feats['wall_symmetry'] = _safe_div_num(
            feats['perc_call_wall'] + feats['perc_put_wall'],
            feats['wall_spread_abs']
        )

    # Gamma flip vs walls (where is flip relative to walls?)
    if 'perc_gamma_flip' in feats.columns:
        if 'perc_call_wall' in feats.columns:
            feats['gamma_flip_to_call_wall'] = feats['perc_call_wall'] - feats['perc_gamma_flip']
        if 'perc_put_wall' in feats.columns:
            feats['gamma_flip_to_put_wall'] = feats['perc_gamma_flip'] - feats['perc_put_wall']

    # GEX vs compression (high GEX with tight walls = high risk)
    if 'gex_abs' in feats.columns and 'wall_to_wall_compression' in feats.columns:
        feats['gex_compression_risk'] = feats['gex_abs'] * feats['wall_to_wall_compression']

    # Historical context combinations
    if 'gamma_flip_low_vs_hist' in feats.columns:
        feats['all_walls_extreme'] = (
            feats['gamma_flip_low_vs_hist'] +
            feats['gamma_flip_high_vs_hist'] +
            feats.get('call_wall_low_vs_hist', 0) +
            feats.get('call_wall_high_vs_hist', 0) +
            feats.get('put_wall_low_vs_hist', 0) +
            feats.get('put_wall_high_vs_hist', 0)
        )

    # ==================== 7. QUANTILE FEATURES ====================
    # Bin key metrics into quantiles for non-linear patterns
    for col in ['net_gex', 'gamma_flip_strike_perc', 'call_wall_strike_perc',
                'put_wall_strike_perc', 'wall_to_wall_compression']:
        if col in feats.columns:
            q_feats = _quantile_onehots(feats[col], q=TOP_Q, prefix=f"{col}__q")
            feats = pd.concat([feats, q_feats], axis=1)

    # ==================== 8. INTERACTIONS WITH CORE FEATURES ====================
    # Combine gamma/wall features with brick and margin features
    core_features = ['margin_to_entry_ratio', 'brick_jump_ratio', 'brick_jump_product']
    gamma_keys = ['gamma_osc', 'net_gex', 'wall_to_wall_compression', 'wall_spread']

    for core in core_features:
        if core in feats.columns:
            for gamma_key in gamma_keys:
                if gamma_key in feats.columns:
                    feats[f"{gamma_key}__x__{core}"] = feats[gamma_key] * feats[core]

    return feats
