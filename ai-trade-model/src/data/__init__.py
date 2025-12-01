"""
Data loading and preprocessing modules.

Modular data pipeline with separate modules for:
- Loading: Load data from various sources
- Validation: Data quality checks
- Splitting: Train/val/test splitting strategies
- Leakage checking: Prevent data leakage
- Preprocessing: General preprocessing functions
"""

from .loader import load_trade_data, load_continuous_data
from .validation import (
    validate_required_columns,
    validate_temporal_order,
    check_missing_values,
    check_duplicates
)
from .splitters import temporal_split, per_group_temporal_split
from .leakage_check import check_forbidden_features, check_future_data_columns
from .preprocessor import preprocess_data

__all__ = [
    # Loader
    'load_trade_data',
    'load_continuous_data',
    # Validation
    'validate_required_columns',
    'validate_temporal_order',
    'check_missing_values',
    'check_duplicates',
    # Splitters
    'temporal_split',
    'per_group_temporal_split',
    # Leakage check
    'check_forbidden_features',
    'check_future_data_columns',
    # Preprocessor
    'preprocess_data',
]
