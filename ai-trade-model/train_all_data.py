#!/usr/bin/env python3
"""
Full Training Script - Load ALL Data
====================================

Load all 188 CSV files and train comprehensive model.
"""

import sys
sys.path.insert(0, 'src')

import pandas as pd
import numpy as np
import glob
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, classification_report

print("="*80)
print("FULL TRAINING - ALL 188 FILES")
print("="*80)

start_time = time.time()

# 1. Load ALL CSV files
print("\n[1/6] Loading ALL trade data from all sectors...")

all_files = glob.glob('data/analysis_noquads_atr/grouped_by_sector/*/*/*top_1.csv')
print(f"   Found {len(all_files)} files")

dfs = []
failed = 0

for i, file in enumerate(all_files, 1):
    try:
        df = pd.read_csv(file, low_memory=False)
        if len(df) > 0:
            dfs.append(df)
            if i % 20 == 0:
                print(f"   [{i}/{len(all_files)}] Loaded {len(dfs)} files successfully...")
    except Exception as e:
        failed += 1
        if failed <= 5:
            print(f"   [ERROR] {file}: {e}")

print(f"\n   ✓ Successfully loaded: {len(dfs)}/{len(all_files)} files")
print(f"   ✗ Failed: {failed} files")

if not dfs:
    print("[ERROR] No data loaded!")
    sys.exit(1)

# Combine all data
print("\n[2/6] Combining all data...")
df_all = pd.concat(dfs, ignore_index=True)
print(f"   ✓ Total rows: {len(df_all):,}")
print(f"   ✓ Memory usage: {df_all.memory_usage(deep=True).sum() / 1024**2:.1f} MB")

# 2. Create label
print("\n[3/6] Creating labels...")
df_all['label'] = (df_all['pnl'] < 0).astype(int)
print(f"   ✓ Loss rate: {df_all['label'].mean():.1%}")
print(f"   ✓ Wins: {(df_all['label'] == 0).sum():,}")
print(f"   ✓ Losses: {(df_all['label'] == 1).sum():,}")

# 3. Build features
print("\n[4/6] Building V18 features...")
feature_start = time.time()

from src.features.v18_pipeline import build_v18_complete_features

X = build_v18_complete_features(df_all)
y = df_all['label'].loc[X.index]

feature_time = time.time() - feature_start
print(f"   ✓ Features: {X.shape}")
print(f"   ✓ Time: {feature_time:.1f} seconds")

# 4. Train/test split (temporal)
print("\n[5/6] Splitting data (70/30 temporal)...")

df_sorted = df_all.sort_values('entry_date').reset_index(drop=True)
split_idx = int(len(df_sorted) * 0.7)

train_idx = df_sorted.index[:split_idx]
test_idx = df_sorted.index[split_idx:]

train_idx = train_idx.intersection(X.index)
test_idx = test_idx.intersection(X.index)

X_train, X_test = X.loc[train_idx], X.loc[test_idx]
y_train, y_test = y.loc[train_idx], y.loc[test_idx]

print(f"   ✓ Train: {len(X_train):,} samples (loss: {y_train.mean():.1%})")
print(f"   ✓ Test:  {len(X_test):,} samples (loss: {y_test.mean():.1%})")

# 5. Train model
print("\n[6/6] Training Random Forest (300 trees)...")
train_start = time.time()

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_leaf=20,
    max_features=0.3,
    class_weight='balanced',
    n_jobs=-1,
    random_state=42,
    verbose=1
)

model.fit(X_train.fillna(0), y_train)
train_time = time.time() - train_start
print(f"   ✓ Training time: {train_time:.1f} seconds")

# Evaluate
print("\n" + "="*80)
print("RESULTS")
print("="*80)

y_pred = model.predict(X_test.fillna(0))
y_proba = model.predict_proba(X_test.fillna(0))[:, 1]

print(f"\nTest Set:")
print(f"  AUC-ROC:  {roc_auc_score(y_test, y_proba):.4f}")
print(f"  Samples:  {len(y_test):,}")

print(f"\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Win', 'Loss']))

# Feature importance
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
print(f"\nTop 15 Features:")
for i, (feat, imp) in enumerate(importances.head(15).items(), 1):
    print(f"  {i:2d}. {feat:45s} {imp:.4f}")

# Timing
total_time = time.time() - start_time
print("\n" + "="*80)
print("TRAINING COMPLETE ✓")
print("="*80)
print(f"\nTiming Summary:")
print(f"  Data loading:      {(feature_start - start_time):.1f}s")
print(f"  Feature building:  {feature_time:.1f}s")
print(f"  Model training:    {train_time:.1f}s")
print(f"  Total time:        {total_time:.1f}s ({total_time/60:.1f} minutes)")

print(f"\nData Summary:")
print(f"  Files loaded:      {len(dfs)}/{len(all_files)}")
print(f"  Total trades:      {len(df_all):,}")
print(f"  Features:          {X.shape[1]}")
print(f"  Model trees:       {model.n_estimators}")
