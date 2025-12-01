"""
Configuration package for V18 Modular Pipeline
"""

from .constants import (
    DATA_BASE_DIR,
    SECTOR_PERFORMANCE_CSV,
    ARTIFACTS_DIR,
    RUN_TIMESTAMP,
    TARGET_COL,
    SYMBOL_COL,
    DATE_COL,
    GAMMA_COL,
    BRICK_COLS,
    K_FEATURES,
    TOP_Q,
    EPS,
    TOP_N_PLOT,
    EXCLUDE_DESC_AND_SIGNAL_FROM_MODEL,
    RF_PARAMS,
    TEMPORAL_TRAIN_RATIO,
    TEMPORAL_VAL_RATIO,
    TEMPORAL_TEST_RATIO,
)

from .sectors import (
    SECTOR_MAPPING,
    TICKER_TO_SECTOR,
    TEST_GROUPS,
)

__all__ = [
    # Constants
    'DATA_BASE_DIR',
    'SECTOR_PERFORMANCE_CSV',
    'ARTIFACTS_DIR',
    'RUN_TIMESTAMP',
    'TARGET_COL',
    'SYMBOL_COL',
    'DATE_COL',
    'GAMMA_COL',
    'BRICK_COLS',
    'K_FEATURES',
    'TOP_Q',
    'EPS',
    'TOP_N_PLOT',
    'EXCLUDE_DESC_AND_SIGNAL_FROM_MODEL',
    'RF_PARAMS',
    'TEMPORAL_TRAIN_RATIO',
    'TEMPORAL_VAL_RATIO',
    'TEMPORAL_TEST_RATIO',
    # Sectors
    'SECTOR_MAPPING',
    'TICKER_TO_SECTOR',
    'TEST_GROUPS',
]
