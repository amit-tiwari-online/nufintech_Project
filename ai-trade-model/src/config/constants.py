"""
Configuration Constants for V18 Modular Pipeline
================================================

This module contains all configuration constants, hyperparameters,
and global settings used throughout the ML pipeline.
"""

import pandas as pd

# ----------------- PATHS -----------------
DATA_BASE_DIR = "/Users/busra/backtest-analyzer/trade-loss-prediction/analysis.noquads.atr.251009.10/grouped_by_filter/top_1_trades"
SECTOR_PERFORMANCE_CSV = "/Users/busra/backtest-analyzer/trade-loss-prediction/ticker_performance_report.csv"
ARTIFACTS_DIR = "./artifacts"
RUN_TIMESTAMP = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")

# ----------------- DATA COLUMNS -----------------
TARGET_COL = "pnl"       # Label: Loss=1 if pnl < 0 else 0
SYMBOL_COL = "symbol"
DATE_COL = "entry_date"  # Only for sorting before lagging (NOT a feature)

# Gamma column (primary gamma indicator, will be lagged by 1 period)
GAMMA_COL = "gamma_flip_strike_perc"

# All gamma and wall columns (will be lagged by 1 period to prevent lookahead)
GAMMA_WALL_COLS = [
    # GEX metrics
    "net_gex",
    "z20_net_gex",
    "neutral_gex",
    # Gamma flip strike
    "gamma_flip_strike",
    "gamma_flip_strike_perc",
    "gamma_flip_strike_perc_exp_mean",
    "gamma_flip_strike_low_vs_hist",
    "gamma_flip_strike_high_vs_hist",
    "gamma_flip_strike_not_near",
    # Call wall
    "max_call_wall_strike",
    "max_call_wall_strike_perc",
    "max_call_wall_strike_perc_exp_mean",
    "max_call_wall_strike_low_vs_hist",
    "max_call_wall_strike_high_vs_hist",
    "max_call_wall_strike_not_near",
    # Put wall
    "min_put_wall_strike",
    "min_put_wall_strike_perc",
    "min_put_wall_strike_perc_exp_mean",
    "min_put_wall_strike_low_vs_hist",
    "min_put_wall_strike_high_vs_hist",
    "min_put_wall_strike_not_near",
    # Percentages
    "perc_gamma_flip_strike",
    "perc_max_call_wall_strike",
    "perc_min_put_wall_strike",
    # Zones and compression
    "neutral_zone",
    "call_wall_compression",
    "put_wall_compression",
    "short_gamma_expansion",
    "gamma_valley",
    "wall_to_wall_compression"
]

# Brick columns to always lag by 1 period (entry-time only features)
BRICK_COLS = [
    "brick_size",
    "jump_size",
    "jump_size_no_delay",
    "reversal_bricks_no_delay"
]

# ----------------- FEATURE ENGINEERING -----------------
K_FEATURES = 120         # SelectKBest dimension (train-only)
TOP_Q = 10               # Quantile bins for per-symbol one-hots
EPS = 1e-6               # Numerical stability for divisions/logs
TOP_N_PLOT = 30          # Number of top items shown in barh plots

# Exclude these from model inputs (kept for analysis only)
EXCLUDE_DESC_AND_SIGNAL_FROM_MODEL = True

# ----------------- RANDOM FOREST HYPERPARAMETERS -----------------
RF_PARAMS = {
    'n_estimators': 600,
    'max_depth': 8,
    'min_samples_leaf': 20,
    'max_features': 0.25,
    'class_weight': 'balanced',
    'bootstrap': True,
    'random_state': 42,
    'n_jobs': -1,
}

# ----------------- TEMPORAL SPLITS -----------------
# For global temporal experiments (Test 5 & 6)
TEMPORAL_TRAIN_RATIO = 0.60
TEMPORAL_VAL_RATIO = 0.20
TEMPORAL_TEST_RATIO = 0.20

# ----------------- PLOTTING -----------------
# Use Agg backend for headless plotting
import matplotlib
matplotlib.use("Agg")

import warnings
warnings.filterwarnings("ignore")
