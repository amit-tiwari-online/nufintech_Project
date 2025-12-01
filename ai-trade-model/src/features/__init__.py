"""
Feature engineering modules.

Modular feature engineering pipeline with separate modules for:
- Base features (entry_cost, margin)
- Brick features (brick parameters, ratios)
- Polynomial features (expansions, transforms)
- Quantile features (binning)
- Gamma features (oscillators, zones)
- Flow structure features (compression, Lyapunov)
"""

# Base features
from .base_features import (
    build_entry_cost_features,
    build_margin_features,
    build_risk_features
)

# Brick features
from .brick_features import (
    build_brick_base_features,
    build_brick_ratios,
    build_brick_interactions
)

# Polynomial features
from .polynomial_features import (
    build_polynomial_expansions,
    build_nonlinear_transforms,
    build_interaction_features
)

# Quantile features
from .quantile_features import build_quantile_features

# V18 complete pipeline
from .v18_pipeline import build_v18_complete_features

# Transformations
from .transformations import _apply_brick_shift, _safe_div_num

# Gamma features
from .gamma_features import _build_gamma_features

# Flow structure features
from .flow_structure import _add_flow_structure_features

# Feature selection
from .selection import select_features, get_feature_importance

__all__ = [
    # Base
    'build_entry_cost_features',
    'build_margin_features',
    'build_risk_features',
    # Brick
    'build_brick_base_features',
    'build_brick_ratios',
    'build_brick_interactions',
    # Polynomial
    'build_polynomial_expansions',
    'build_nonlinear_transforms',
    'build_interaction_features',
    # Quantile
    'build_quantile_features',
    # V18 pipeline
    'build_v18_complete_features',
    # Transformations
    '_apply_brick_shift',
    '_safe_div_num',
    # Gamma
    '_build_gamma_features',
    # Flow structure
    '_add_flow_structure_features',
    # Selection
    'select_features',
    'get_feature_importance',
]
