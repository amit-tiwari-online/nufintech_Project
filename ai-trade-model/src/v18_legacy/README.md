# V18 Modular ML Pipeline

A clean, modular, and maintainable machine learning pipeline for trade loss prediction.

## Overview

This is a refactored version of the V18 pipeline, organized into logical modules for easier maintenance, testing, and extension.

## Project Structure

```
v18_modular/
├── config/                 # Configuration and constants
│   ├── constants.py       # Hyperparameters, paths, settings
│   └── sectors.py         # Sector mappings and test groups
│
├── data/                  # Data loading and splitting
│   ├── loader.py          # Load ticker data from CSV
│   └── splits.py          # Temporal splitting strategies
│
├── features/              # Feature engineering
│   ├── engineering.py     # Main feature building pipeline
│   ├── transformations.py # Low-level transforms (lag, quantiles, etc.)
│   ├── gamma_features.py  # Gamma-specific features
│   ├── flow_structure.py  # Flow/structure meta-features
│   └── selection.py       # Feature space unification and merging
│
├── models/                # Model training
│   └── training.py        # Random Forest training and threshold optimization
│
├── metrics/               # Performance metrics
│   ├── classification.py  # Classification metrics (AUC, F1, etc.)
│   └── pnl.py             # PnL improvement metrics
│
├── visualization/         # Plotting
│   └── plots.py           # Confusion matrix, ROC, feature importance
│
├── utils/                 # Utilities
│   └── helpers.py         # ensure_dir, safe_read_csv, etc.
│
├── __init__.py            # Package initialization
├── test_pipeline.py       # Simple test script
└── README.md              # This file
```

## Key Features

### No Data Leakage

- All brick columns and gamma features are **lagged by 1 period**
- Only entry-time information is used
- No price, time, or future data in features

### Modular Design

Each module has a single responsibility:
- **config**: All settings in one place
- **data**: Loading and splitting logic
- **features**: Feature engineering separated into logical components
- **models**: Training isolated from other concerns
- **metrics**: Comprehensive evaluation
- **visualization**: Plotting functions

### Easy to Test

Each module can be tested independently:

```python
# Test feature engineering
from v18_modular.features import build_features
X = build_features(df)

# Test model training
from v18_modular.models import fit_rf
model = fit_rf(X, y)

# Test metrics
from v18_modular.metrics import calculate_comprehensive_metrics
metrics = calculate_comprehensive_metrics(y_true, y_pred, y_proba)
```

### Easy to Extend

Want to add a new feature? Edit `features/engineering.py`.
Want to try a different model? Create `models/xgboost.py`.
Want new metrics? Add to `metrics/classification.py`.

## Quick Start

### 1. Test Single Ticker

```bash
cd /Users/busra/backtest-analyzer/trade-loss-prediction/v18_modular
python test_pipeline.py
```

This will:
- Load AAPL data
- Build features
- Train model
- Calculate metrics
- Save plots to `./test_output/AAPL/`

### 2. Use in Your Code

```python
from v18_modular.data import load_ticker_data
from v18_modular.features import build_features, build_label, select_model_inputs
from v18_modular.models import fit_rf, youden_threshold
from v18_modular.metrics import calculate_comprehensive_metrics

# Load data
df = load_ticker_data('AAPL', 'Technology')

# Build features
X = build_features(df)
y = build_label(df['pnl'])
X_model = select_model_inputs(X)

# Train/test split (use your preferred method)
# ... split code here ...

# Train
model = fit_rf(X_train, y_train)

# Predict
y_proba = model.predict_proba(X_test)[:, 1]
threshold = youden_threshold(y_test, y_proba)
y_pred = (y_proba >= threshold).astype(int)

# Evaluate
metrics = calculate_comprehensive_metrics(y_test, y_pred, y_proba)
print(f"AUC-ROC: {metrics['auc_roc']:.4f}")
```

## Configuration

Edit `config/constants.py` to change:

```python
# Data paths
DATA_BASE_DIR = "/path/to/your/data"

# Feature engineering
K_FEATURES = 120      # SelectKBest dimension
TOP_Q = 10            # Quantile bins

# Random Forest hyperparameters
RF_PARAMS = {
    'n_estimators': 600,
    'max_depth': 8,
    'min_samples_leaf': 20,
    'max_features': 0.25,
    'class_weight': 'balanced',
}
```

Edit `config/sectors.py` to modify sector mappings or test groups.

## Feature Engineering Pipeline

The feature engineering follows this sequence:

1. **Lag brick/gamma columns** (`_apply_brick_shift`)
   - Prevents data leakage
   - Uses only previous bar information

2. **Base features**
   - entry_cost, margin (log transformed)
   - Lagged brick knobs

3. **Ratios**
   - margin_to_entry_ratio
   - brick_jump_ratio
   - risk_percentage

4. **Polynomial expansions**
   - Squared, cubed terms

5. **Interactions**
   - Cross-products of key features

6. **Nonlinear transforms**
   - sqrt, reciprocal, tanh z-score

7. **Quantile binning**
   - Per-symbol equal-frequency bins

8. **Flow/structure features**
   - Compression, curvature, elasticity
   - Entropy, Lyapunov exponents

9. **Gamma features**
   - Oscillator, zones, peaks/troughs
   - Direction, crossovers

All formulas are documented in the code.

## Model Training

Random Forest with regularization:

```python
RF_PARAMS = {
    'n_estimators': 600,     # More trees = more stable
    'max_depth': 8,          # Prevent overfitting
    'min_samples_leaf': 20,  # Minimum samples per leaf
    'max_features': 0.25,    # Feature subsampling
    'class_weight': 'balanced',  # Handle class imbalance
}
```

Threshold optimization using **Youden's J statistic**:
- Maximizes (TPR - FPR)
- Finds optimal decision boundary

## Metrics

### Classification Metrics
- AUC-ROC, AUC-PR
- Accuracy, Balanced Accuracy
- Precision, Recall, F1, F2
- Specificity, NPV
- MCC, Cohen's Kappa
- Log Loss, Brier Score

### PnL Metrics
- Original vs Filtered total PnL
- Win/loss rates
- Average win/loss sizes
- Sharpe ratio
- Loss reduction %
- Win retention %
- Trade retention %

## Temporal Splitting

Two strategies available:

### Global Temporal Split
```python
from v18_modular.data import temporal_split_data

train, val, test = temporal_split_data(
    ticker_feats,
    tickers=['AAPL', 'MSFT', 'GOOGL'],
    train_pct=0.6,
    val_pct=0.2
)
```

Merges all tickers, then splits by time: 60% / 20% / 20%

### Per-Ticker Temporal Split
```python
from v18_modular.data import per_ticker_temporal_split_data

train, val, test = per_ticker_temporal_split_data(
    ticker_feats,
    tickers=['AAPL', 'MSFT', 'GOOGL'],
    train_pct=0.6,
    val_pct=0.2
)
```

Splits each ticker 60/20/20, then merges. Preserves per-ticker temporal integrity.

## Comparison with Original V18

### Original V18
- **1 monolithic file**: 1165 lines
- Hard to test individual components
- Difficult to modify without breaking things
- Mixed concerns (data loading + features + training + evaluation)

### V18 Modular
- **Multiple focused modules**: ~100-300 lines each
- Easy to test each component
- Easy to modify or extend
- Separation of concerns
- Same algorithms and logic

## Development

### Adding a New Feature

1. Edit `features/engineering.py`
2. Add your feature calculation in `build_features()`
3. Test independently:

```python
from v18_modular.features import build_features
X = build_features(test_df)
assert 'my_new_feature' in X.columns
```

### Changing the Model

1. Create `models/xgboost.py`:

```python
from xgboost import XGBClassifier

def fit_xgb(X, y):
    model = XGBClassifier(...)
    model.fit(X, y)
    return model
```

2. Use it:

```python
from v18_modular.models import fit_xgb
model = fit_xgb(X_train, y_train)
```

### Adding New Metrics

1. Edit `metrics/classification.py` or `metrics/pnl.py`
2. Add your metric to the relevant function
3. It will automatically be included in all results

## Requirements

```
pandas
numpy
scikit-learn
matplotlib
seaborn
```

## Notes

- All features are **entry-time only** (no lookahead bias)
- Brick/gamma columns are lagged by 1 period
- Random Forest is regularized to prevent overfitting
- Threshold is optimized using Youden's J statistic
- Per-symbol quantile binning handles different price ranges

## Support

For questions or issues, refer to:
- `MODEL_DOCUMENTATION.md` - Complete technical documentation
- `DATA_DOCUMENTATION.md` - Data pipeline and column definitions
- Code comments - Inline documentation

---

**Version**: 18.0.0 (Modular)
**Based on**: Original V18 pipeline
**Maintained by**: Trade Loss Prediction Team
