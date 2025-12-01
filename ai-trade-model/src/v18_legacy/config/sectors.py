"""
Sector Mappings and Test Group Configurations
=============================================

This module contains:
- GICS sector mappings for all tickers
- Test group definitions and descriptions
- Ticker-to-sector reverse mapping
"""

from typing import Dict, List

# ----------------- SECTOR MAPPING (GICS) -----------------
SECTOR_MAPPING: Dict[str, List[str]] = {
    'Technology': [
        'AAPL', 'ADBE', 'AMD', 'AVGO', 'CRM', 'CSCO',
        'GOOGL', 'INTC', 'META', 'MSFT', 'NVDA', 'ORCL'
    ],
    'Healthcare': [
        'BMY', 'DHR', 'JNJ', 'LLY', 'MRK', 'PFE', 'TMO', 'UNH'
    ],
    'Financials': [
        'BAC', 'BLK', 'C', 'GS', 'JPM', 'MA', 'MS', 'V', 'WFC'
    ],
    'Energy': [
        'COP', 'CVX', 'EOG', 'HAL', 'KMI', 'MPC',
        'OXY', 'PSX', 'SLB', 'XOM'
    ],
    'Consumer Discretionary': [
        'AMZN', 'BKNG', 'DIS', 'HD', 'LOW', 'MCD',
        'NKE', 'ROST', 'SBUX', 'TJX', 'TSLA'
    ],
    'Consumer Staples': [
        'CL', 'COST', 'KMB', 'KO', 'MDLZ', 'MO',
        'PEP', 'PG', 'PM', 'WMT'
    ],
    'Industrials': [
        'BA', 'CAT', 'DE', 'ETN', 'GE', 'HON',
        'LMT', 'RTX', 'UNP', 'UPS'
    ],
    'Materials': [
        'ALB', 'APD', 'DOW', 'FCX', 'LIN', 'MLM', 'NUE', 'SHW'
    ],
    'Utilities': [
        'AEP', 'DUK', 'EXC', 'NEE', 'SO'
    ],
    'Real Estate': [
        'AMT', 'CCI', 'PLD'
    ],
    'Communication Services': [
        'CHTR', 'CMCSA', 'EA', 'NFLX', 'T', 'TMUS', 'VZ'
    ]
}

# Create reverse mapping: ticker -> sector
TICKER_TO_SECTOR: Dict[str, str] = {}
for sector, tickers in SECTOR_MAPPING.items():
    for ticker in tickers:
        TICKER_TO_SECTOR[ticker] = sector


# ----------------- TEST GROUP DEFINITIONS -----------------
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
