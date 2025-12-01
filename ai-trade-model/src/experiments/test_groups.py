"""
Test Grouping System
====================

Defines 6 different test strategies for comprehensive model evaluation:

PER-SECTOR TESTS (1-4):
- TEST 1: In-sample validation (same top 3 stocks used for training)
- TEST 2: Sector generalization (other stocks in same sector)
- TEST 3: Cross-sector generalization (top 10 from other sectors)
- TEST 4: Universal model test (all available tickers)

GLOBAL TEMPORAL TESTS (5-6):
- TEST 5: Global temporal split (merge all → split by time 60/20/20)
- TEST 6: Per-ticker temporal split (split each ticker → merge)
"""

from typing import Dict

# Test group configurations
TEST_GROUPS = {
    'train_top3': {
        'short': 'InSample_Top3',
        'csv_prefix': 'train_top3',
        'full': 'TEST 1: IN-SAMPLE VALIDATION (Training Stocks)',
        'description': 'Tests on same top 3 stocks used for training. Validates model learning capability.'
    },
    'same_sector_others': {
        'short': 'SectorGen_OtherStocks',
        'csv_prefix': 'sector_others',
        'full': 'TEST 2: SECTOR GENERALIZATION (Other Sector Stocks)',
        'description': 'Tests on other stocks within the same sector. Evaluates within-sector transferability.'
    },
    'other_sectors_top10': {
        'short': 'CrossSector_Top10',
        'csv_prefix': 'cross_sector',
        'full': 'TEST 3: CROSS-SECTOR GENERALIZATION (Top 10 from Other Sectors)',
        'description': 'Tests on top 10 performers from all other sectors. Evaluates cross-sector applicability.'
    },
    'all_tickers': {
        'short': 'Universal_AllTickers',
        'csv_prefix': 'all_tickers',
        'full': 'TEST 4: UNIVERSAL MODEL TEST (All Available Tickers)',
        'description': 'Tests on ALL available tickers across all sectors. Evaluates universal model performance.'
    },
    'temporal_val': {
        'short': 'GlobalTemporal_Val',
        'csv_prefix': 'global_temporal_val',
        'full': 'TEST 5: GLOBAL TEMPORAL VALIDATION (Time-Based Split)',
        'description': 'Validation set from global temporal split (all tickers merged, then 60% train / 20% val / 20% test). Tests time-series robustness.'
    },
    'temporal_test': {
        'short': 'GlobalTemporal_Test',
        'csv_prefix': 'global_temporal_test',
        'full': 'TEST 5: GLOBAL TEMPORAL TEST (Time-Based Split)',
        'description': 'Test set from global temporal split (all tickers merged, then 60% train / 20% val / 20% test). Final evaluation on unseen future data.'
    },
    'per_ticker_temporal_val': {
        'short': 'PerTickerTemporal_Val',
        'csv_prefix': 'per_ticker_temporal_val',
        'full': 'TEST 6: PER-TICKER TEMPORAL VALIDATION (Per-Ticker Time Split)',
        'description': 'Validation set from per-ticker temporal split (each ticker split 60-20-20, then merged). Ensures temporal integrity per ticker.'
    },
    'per_ticker_temporal_test': {
        'short': 'PerTickerTemporal_Test',
        'csv_prefix': 'per_ticker_temporal_test',
        'full': 'TEST 6: PER-TICKER TEMPORAL TEST (Per-Ticker Time Split)',
        'description': 'Test set from per-ticker temporal split (each ticker split 60-20-20, then merged). Final evaluation with per-ticker temporal integrity.'
    }
}


def get_test_group_info(group_key: str, field: str = 'full') -> str:
    """
    Get information about a test group.

    Args:
        group_key: Test group key (e.g., 'train_top3', 'temporal_val')
        field: Field to retrieve ('short', 'full', 'description', 'csv_prefix')

    Returns:
        Requested information string

    Example:
        >>> get_test_group_info('train_top3', 'description')
        'Tests on same top 3 stocks used for training. Validates model learning capability.'
    """
    if group_key not in TEST_GROUPS:
        raise ValueError(f"Unknown test group: {group_key}")

    return TEST_GROUPS[group_key].get(field, '')


def get_per_sector_test_groups() -> Dict:
    """
    Get only per-sector test groups (TEST 1-4).

    Returns:
        Dictionary with test groups that run per sector
    """
    per_sector_keys = ['train_top3', 'same_sector_others', 'other_sectors_top10', 'all_tickers']
    return {k: TEST_GROUPS[k] for k in per_sector_keys}


def get_global_temporal_test_groups() -> Dict:
    """
    Get only global temporal test groups (TEST 5-6).

    Returns:
        Dictionary with global temporal test groups
    """
    temporal_keys = ['temporal_val', 'temporal_test', 'per_ticker_temporal_val', 'per_ticker_temporal_test']
    return {k: TEST_GROUPS[k] for k in temporal_keys}
