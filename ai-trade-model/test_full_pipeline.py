#!/usr/bin/env python3
"""
Full Pipeline Test - Train Model on Real Trade Data
===================================================

Load real trade data, build V18 features, train model.
"""

import sys
import os
sys.path.insert(0, 'src')

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report

print("="*80)
print("FULL PIPELINE TEST - V18 MODEL TRAINING")
print("="*80)

# Import modular components
print("\n[1/7] Importing modules...")
from src.features.v18_pipeline import build_v18_complete_features
from src.data.validation import validate_required_columns
from src.data.splitters import temporal_split
from src.data.leakage_check import check_forbidden_features

# Load trade data
print("\n[2/7] Loading trade data...")
csv_file = 'data/analysis_noquads_atr/grouped_by_sector/materials/short/ALB_2023-04-04_2025-09-30_5min_short.renko_trades.all.v3.4l.top_1.csv'

df = pd.read_csv(csv_file)
print(f"   ✓ Loaded {len(df)} trades from ALB")
print(f"   ✓ Columns: {df.shape[1]}")

# Create binary label (1=loss, 0=win)
df['label'] = (df['pnl'] < 0).astype(int)
print(f"   ✓ Loss rate: {df['label'].mean():.1%}")

# Validate
print("\n[3/7] Validating data...")
required_cols = ['entry_date', 'entry_cost', 'margin', 'brick_size', 'jump_size', 'label']
validate_required_columns(df, required_cols)
print("   ✓ All required columns present")

# Build features
print("\n[4/7] Building V18 features...")
X = build_v18_complete_features(df)
y = df['label'].loc[X.index]

print(f"   ✓ Feature matrix: {X.shape}")
print(f"   ✓ Features: {X.shape[1]} total")

# Check for leakage
print("\n[5/7] Checking for data leakage...")
check_forbidden_features(X)
print("   ✓ No forbidden features")

# Split data temporally
print("\n[6/7] Splitting data (60/20/20 temporal)...")
df_sorted = df.sort_values('entry_date').reset_index(drop=True)
train_df, val_df, test_df = temporal_split(df_sorted, 0.6, 0.2, 0.2)

# Get corresponding features
train_idx = train_df.index.intersection(X.index)
val_idx = val_df.index.intersection(X.index)
test_idx = test_df.index.intersection(X.index)

X_train, y_train = X.loc[train_idx], y.loc[train_idx]
X_val, y_val = X.loc[val_idx], y.loc[val_idx]
X_test, y_test = X.loc[test_idx], y.loc[test_idx]

print(f"   ✓ Train: {len(X_train)} samples (loss rate: {y_train.mean():.1%})")
print(f"   ✓ Val:   {len(X_val)} samples (loss rate: {y_val.mean():.1%})")
print(f"   ✓ Test:  {len(X_test)} samples (loss rate: {y_test.mean():.1%})")

# Train model
print("\n[7/7] Training Random Forest...")
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=20,
    min_samples_leaf=10,
    random_state=42,
    n_jobs=-1,
    verbose=0
)

model.fit(X_train.fillna(0), y_train)
print("   ✓ Model trained")

# Evaluate
print("\n" + "="*80)
print("EVALUATION RESULTS")
print("="*80)

y_pred_val = model.predict(X_val.fillna(0))
y_proba_val = model.predict_proba(X_val.fillna(0))[:, 1]

y_pred_test = model.predict(X_test.fillna(0))
y_proba_test = model.predict_proba(X_test.fillna(0))[:, 1]

print("\nValidation Set:")
print(f"  AUC-ROC: {roc_auc_score(y_val, y_proba_val):.4f}")
print(f"  Accuracy: {accuracy_score(y_val, y_pred_val):.4f}")

print("\nTest Set:")
print(f"  AUC-ROC: {roc_auc_score(y_test, y_proba_test):.4f}")
print(f"  Accuracy: {accuracy_score(y_test, y_pred_test):.4f}")

print("\nClassification Report (Test):")
print(classification_report(y_test, y_pred_test, target_names=['Win', 'Loss']))

# Feature importance
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nTop 10 Features:")
for i, (feat, imp) in enumerate(importances.head(10).items(), 1):
    print(f"  {i:2d}. {feat:40s} {imp:.4f}")

print("\n" + "="*80)
print("PIPELINE TEST COMPLETE ✓")
print("="*80)
print("\nSummary:")
print(f"  - Data: ALB trade data ({len(df)} trades)")
print(f"  - Features: {X.shape[1]} V18 features")
print(f"  - Model: Random Forest (100 trees)")
print(f"  - Test AUC-ROC: {roc_auc_score(y_test, y_proba_test):.4f}")
print(f"  - All modular components working ✓")
