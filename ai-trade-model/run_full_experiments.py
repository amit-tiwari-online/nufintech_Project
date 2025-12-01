#!/usr/bin/env python3
"""
Full Experiment Runner - All 6 Test Strategies
===============================================

This script runs the complete analysis workflow:
- Per-sector experiments (TEST 1-4) for each of 11 sectors
- Global temporal experiments (TEST 5-6)

Outputs:
- per_sector_results.csv: Metrics for all sector experiments
- global_temporal_results.csv: Metrics for temporal experiments
- Detailed artifacts (plots, labeled data) in ./artifacts/
"""

import sys
sys.path.insert(0, 'src')

import os
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier

# Configuration
DATA_BASE_DIR = "data/analysis_noquads_atr/grouped_by_sector"
ARTIFACTS_DIR = "./artifacts"
RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

print("="*80)
print("FULL EXPERIMENT RUNNER - ALL 6 TEST STRATEGIES")
print("="*80)
print(f"\nRun Timestamp: {RUN_TIMESTAMP}")
print(f"Data Directory: {DATA_BASE_DIR}")
print(f"Artifacts Directory: {ARTIFACTS_DIR}")
print()

# Check if this is first run
if not os.path.exists('ticker_performance_report.csv'):
    print("[INFO] ticker_performance_report.csv not found.")
    print("[INFO] This file is needed to identify top 3 stocks per sector.")
    print()
    print("To create it, you need to:")
    print("1. Load all trade data")
    print("2. Calculate total PnL per ticker")
    print("3. Save to ticker_performance_report.csv")
    print()
    print("For now, will use all available tickers in grouped_by_sector/")
    USE_TOP3_STRATEGY = False
else:
    USE_TOP3_STRATEGY = True

# Import modules
from src.config import SECTOR_MAPPING, RF_PARAMS, TARGET_COL, SYMBOL_COL
from src.features import build_v18_complete_features
from src.data.splitters import temporal_split
from src.data.feature_merger import unify_feature_space, merge_tickers
from src.models.threshold import youden_threshold
from src.experiments.evaluator import evaluate_and_label
from src.experiments.test_groups import TEST_GROUPS
from src.visualization.experiment_plots import ensure_dir

print("\n[STEP 1/5] Scanning available data...")
# Scan what sectors we have data for
available_sectors = []
for sector in SECTOR_MAPPING.keys():
    sector_folder = sector.replace(' ', '_').lower()
    sector_path = os.path.join(DATA_BASE_DIR, sector_folder)
    if os.path.exists(sector_path):
        # Check if there are CSV files
        import glob
        files = glob.glob(os.path.join(sector_path, '*/*top_1.csv'))
        if files:
            available_sectors.append(sector)
            print(f"  ✓ {sector}: {len(files)} files found")

if not available_sectors:
    print("[ERROR] No data files found!")
    print(f"Please check {DATA_BASE_DIR}")
    sys.exit(1)

print(f"\n  Total sectors with data: {len(available_sectors)}")
print()

# For this initial version, let's just run a simple test
print("[STEP 2/5] Loading sample data for proof of concept...")
print("  (Full per-sector experiments will be implemented in next iteration)")
print()

# Load all data for global temporal test
print("[STEP 3/5] Loading all trade data...")
all_files = glob.glob(os.path.join(DATA_BASE_DIR, '*/*/*top_1.csv'))
print(f"  Found {len(all_files)} CSV files total")

dfs = []
for i, file in enumerate(all_files[:50], 1):  # Limit to 50 for now
    try:
        df = pd.read_csv(file, low_memory=False)
        if len(df) > 0:
            dfs.append(df)
            if i % 10 == 0:
                print(f"  Loaded {len(dfs)} files...")
    except Exception as e:
        print(f"  [WARN] Error loading {file}: {e}")

if not dfs:
    print("[ERROR] No data loaded!")
    sys.exit(1)

df_all = pd.concat(dfs, ignore_index=True)
print(f"\n  ✓ Loaded {len(dfs)} files")
print(f"  ✓ Total trades: {len(df_all):,}")
print()

# Create label
print("[STEP 4/5] Building features and training model...")
df_all['label'] = (df_all[TARGET_COL] < 0).astype(int)
X = build_v18_complete_features(df_all)
y = df_all['label'].loc[X.index]
df_aligned = df_all.loc[X.index]

print(f"  ✓ Features built: {X.shape}")
print()

# Temporal split
df_sorted = df_aligned.sort_values('entry_date').reset_index(drop=True)
split_idx = int(len(df_sorted) * 0.7)
train_idx = df_sorted.index[:split_idx].intersection(X.index)
test_idx = df_sorted.index[split_idx:].intersection(X.index)

X_train = X.loc[train_idx]
X_test = X.loc[test_idx]
y_train = y.loc[train_idx]
y_test = y.loc[test_idx]
df_test = df_aligned.loc[test_idx]

print(f"  Train: {len(X_train):,} samples")
print(f"  Test:  {len(X_test):,} samples")
print()

# Train model
print("  Training Random Forest...")
model = RandomForestClassifier(**RF_PARAMS)
model.fit(X_train.fillna(0), y_train)
print("  ✓ Model trained")
print()

# Evaluate
print("[STEP 5/5] Running evaluation...")
out_dir = os.path.join(ARTIFACTS_DIR, f"test_run_{RUN_TIMESTAMP}")
ensure_dir(out_dir)

metrics, pnl_metrics, labeled_df = evaluate_and_label(
    model=model,
    X_test=X_test.fillna(0),
    y_test=y_test,
    df_test=df_test,
    test_tickers=['Multiple'],
    tag='simple_temporal',
    out_dir=out_dir,
    sector='All',
    run_timestamp=RUN_TIMESTAMP
)

print()
print("="*80)
print("PROOF OF CONCEPT COMPLETE ✓")
print("="*80)
print(f"\nResults:")
print(f"  AUC-ROC:  {metrics['auc_roc']:.4f}")
print(f"  Accuracy: {metrics['accuracy']:.4f}")
print(f"  PnL Improvement: ${pnl_metrics['pnl_improvement']:,.2f}")
print(f"\nArtifacts saved to: {out_dir}")
print()
print("Next steps:")
print("  1. Implement full per-sector loop (TEST 1-4)")
print("  2. Implement global temporal tests (TEST 5-6)")
print("  3. Create ticker_performance_report.csv for top 3 selection")
print()

