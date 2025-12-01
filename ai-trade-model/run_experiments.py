#!/usr/bin/env python3
"""
Comprehensive ML Experiments Runner
====================================

Runs all 6 test strategies from the analysis code:
- TEST 1-4: Per-sector experiments
- TEST 5-6: Global temporal experiments

This script integrates the complete analysis workflow into the modular codebase.
"""

import sys
sys.path.insert(0, 'src')

import os
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

print("="*80)
print("COMPREHENSIVE ML EXPERIMENTS - ALL 6 TEST STRATEGIES")
print("="*80)
print("\nThis will run:")
print("  - TEST 1: In-sample validation (per sector)")
print("  - TEST 2: Sector generalization (per sector)")
print("  - TEST 3: Cross-sector generalization (per sector)")
print("  - TEST 4: Universal model test (per sector)")
print("  - TEST 5: Global temporal split (60/20/20)")
print("  - TEST 6: Per-ticker temporal split (60/20/20)")
print()

# Configuration
DATA_BASE_DIR = "data/analysis_noquads_atr/grouped_by_sector"
ARTIFACTS_DIR = "./artifacts"
RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

# Import modules
from src.experiments.sector_loader import (
    load_top_stocks_per_sector,
    get_top_n_from_other_sectors,
    get_all_available_tickers,
    build_feature_table_for_tickers
)
from src.experiments.test_groups import TEST_GROUPS
from src.config import SECTOR_MAPPING

# Check if ticker performance CSV exists
PERF_CSV = "ticker_performance_report.csv"
if not os.path.exists(PERF_CSV):
    print(f"[ERROR] {PERF_CSV} not found!")
    print("Please create ticker performance report first.")
    sys.exit(1)

print(f"[CONFIG] Data directory: {DATA_BASE_DIR}")
print(f"[CONFIG] Artifacts directory: {ARTIFACTS_DIR}")
print(f"[CONFIG] Run timestamp: {RUN_TIMESTAMP}")
print()

# Load top stocks
print("[1/3] Loading top stocks per sector...")
sector_stocks = load_top_stocks_per_sector(PERF_CSV)
print()

# Build feature table for all tickers
print("[2/3] Building features for all tickers (this may take a while)...")
all_tickers = get_all_available_tickers(sector_stocks)
print(f"   Total tickers to process: {len(all_tickers)}")

ticker_feats = build_feature_table_for_tickers(all_tickers, sector_stocks, DATA_BASE_DIR)
print(f"   Successfully built features for {len(ticker_feats)} tickers")
print()

# Run experiments
print("[3/3] Running experiments...")
print("\nThis script is ready. Full experiment runner implementation coming next...")
print("Files created so far:")
print("  ✓ src/metrics/comprehensive_metrics.py")
print("  ✓ src/models/threshold.py")
print("  ✓ src/experiments/test_groups.py")
print("  ✓ src/experiments/sector_loader.py")
print("  ✓ src/visualization/experiment_plots.py")
print("\nNext: Implement full experiment runner logic")

