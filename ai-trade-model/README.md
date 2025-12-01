# AI Trade Model - Production ML Pipeline

Machine learning pipeline for predicting trade outcomes using V18 features with comprehensive gamma/wall analysis.

## Quick Start

```bash
# Simple 70/30 temporal split (recommended for quick testing)
python3 train_all_data.py          # ~40 seconds, 188 files

# Fast test (20 files for development)
python3 train_fast.py               # ~3 seconds, 20 files

# Advanced training strategies
python3 train_global_temporal.py    # 60/20/20 global temporal split
python3 train_per_ticker_temporal.py # Per-ticker 60/20/20 split
python3 train_per_sector.py         # One model per sector (11 models)
```

## Performance ✓

### Full Dataset (ALL 188 files)

- **Total trades:** 83,770
- **Train samples:** 58,638
- **Test samples:** 25,132
- **Training time:** 40.2 seconds

**Results:**
- **AUC-ROC:** 0.6926 ✓
- **Accuracy:** 61%
- **Precision (Loss):** 0.68
- **Recall (Loss):** 0.61 (improved!)
- **F1-Score:** 0.64

### Top Features (Importance)

1. **reversal_bricks_no_delay** (37.53%) - Dominant feature
2. **leverage_divergence** (12.42%)
3. **reversal_intensity** (2.31%)
4. **local_lyapunov** (2.07%) - Chaos theory measure
5. **flow_compression_index** (1.54%)
6. **call_wall_strike_perc_exp_mean** (1.10%) - Option walls
7. **wall_spread__x__brick_jump_product** (1.04%) - Wall interactions

## Project Structure

```
ai-trade-model/
├── src/                          # 60 modular files
│   ├── features/                 # Feature engineering (12 modules)
│   │   ├── v18_pipeline.py       # Main pipeline (214 features)
│   │   ├── gamma_wall_features.py # 30 gamma/wall columns + derived
│   │   ├── flow_structure.py     # Flow compression, Lyapunov
│   │   └── ...
│   ├── data/                     # Data pipeline (6 modules)
│   ├── models/                   # ML models (4 modules)
│   └── metrics/                  # Evaluation metrics
│
├── data/                         # 7.9 GB
│   ├── continuous_indicators/    # 96 tickers (3.1 GB)
│   └── analysis_noquads_atr/     # 188 files (4.8 GB)
│       └── grouped_by_sector/    # 11 sectors
│
├── Training Scripts
│   ├── train_all_data.py             # Simple 70/30 split (recommended)
│   ├── train_global_temporal.py      # 60/20/20 global temporal
│   ├── train_per_ticker_temporal.py  # Per-ticker 60/20/20
│   ├── train_per_sector.py           # One model per sector
│   └── train_fast.py                 # Quick test (20 files)
│
└── test_full_pipeline.py         # Pipeline validation
```

## Features

### V18 Pipeline (214 features)

**Core Features:**
- Base: entry_cost, margin
- Brick: brick_size, jump_size, reversal_bricks
- Flow: compression_index, curvature, Lyapunov
- Risk: leverage_divergence, risk_elasticity

**Gamma/Wall Features (70 features):**
- **GEX Metrics (3):** net_gex, z20_net_gex, neutral_gex
- **Gamma Flip (9):** strike, percentages, historical context
- **Call Walls (9):** max call wall strikes, compression
- **Put Walls (9):** min put wall strikes, compression
- **Compression (5):** neutral_zone, wall_to_wall_compression, gamma_valley
- **Derived (35):** wall spread, interactions, ratios

**Engineered Features:**
- Polynomial expansions (squared, cubed)
- Interaction terms (cross-products)
- Quantile bins (10 bins per feature)
- Lagged features (1 period lag)

### Data Pipeline

**Validation:**
- Required column checking
- Temporal ordering verification
- Data leakage prevention
- Forbidden features detection

**Splitting:**
- Temporal split only (no shuffle)
- Maintains time-series integrity
- 70/30 train/test ratio

## Usage

### Train Model

```python
import sys
sys.path.insert(0, 'src')

from src.features import build_v18_complete_features
from src.data import temporal_split

# Load data
import pandas as pd
import glob

files = glob.glob('data/analysis_noquads_atr/grouped_by_sector/*/*/*top_1.csv')
dfs = [pd.read_csv(f) for f in files]
df = pd.concat(dfs, ignore_index=True)

# Create label
df['label'] = (df['pnl'] < 0).astype(int)

# Build features (214 features including all gamma/wall data)
X = build_v18_complete_features(df)
y = df['label'].loc[X.index]

# Train
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(n_estimators=300, n_jobs=-1)
model.fit(X.fillna(0), y)
```

### Evaluate

```python
from sklearn.metrics import roc_auc_score, classification_report

y_proba = model.predict_proba(X_test.fillna(0))[:, 1]
y_pred = model.predict(X_test.fillna(0))

auc = roc_auc_score(y_test, y_proba)
print(f"AUC-ROC: {auc:.4f}")
print(classification_report(y_test, y_pred))
```

## Data

### Available Data (7.9 GB)

**1. Trade Analysis (4.8 GB)**
- Location: `data/analysis_noquads_atr/`
- Files: 188 CSV files
- Rows: 83,770 trades
- Columns: 80 (including 30 gamma/wall features)
- Format: Trade-level data with entry_cost, margin, brick parameters, comprehensive gamma features

**Gamma/Wall Columns (30):**
```
GEX Metrics:
  - net_gex, z20_net_gex, neutral_gex

Gamma Flip Strike:
  - gamma_flip_strike, gamma_flip_strike_perc, gamma_flip_strike_perc_exp_mean
  - gamma_flip_strike_low_vs_hist, gamma_flip_strike_high_vs_hist
  - gamma_flip_strike_not_near, perc_gamma_flip_strike

Call Walls:
  - max_call_wall_strike, max_call_wall_strike_perc, max_call_wall_strike_perc_exp_mean
  - max_call_wall_strike_low_vs_hist, max_call_wall_strike_high_vs_hist
  - max_call_wall_strike_not_near, perc_max_call_wall_strike

Put Walls:
  - min_put_wall_strike, min_put_wall_strike_perc, min_put_wall_strike_perc_exp_mean
  - min_put_wall_strike_low_vs_hist, min_put_wall_strike_high_vs_hist
  - min_put_wall_strike_not_near, perc_min_put_wall_strike

Compression:
  - neutral_zone, call_wall_compression, put_wall_compression
  - short_gamma_expansion, gamma_valley, wall_to_wall_compression
```

**Structure:**
```
grouped_by_sector/
├── technology/        # AAPL, MSFT, GOOGL, etc.
├── financials/        # JPM, BAC, GS, etc.
├── healthcare/        # JNJ, UNH, PFE, etc.
├── energy/            # XOM, CVX, COP, etc.
├── materials/         # ALB, FCX, LIN, etc.
└── ...               # 11 sectors total
```

**2. Continuous Indicators (3.1 GB)**
- Location: `data/continuous_indicators/`
- Files: 96 stock tickers
- Format: OHLCV + technical indicators

### Sectors (11 total)

Technology, Financials, Healthcare, Energy, Materials, Industrials,
Consumer Discretionary, Consumer Staples, Communication Services,
Utilities, Real Estate

## Technical Details

### Training Configuration

```python
RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_leaf=20,
    max_features=0.3,
    class_weight='balanced',
    n_jobs=-1,
    random_state=42
)
```

### Performance Metrics

- **AUC-ROC:** 0.6926 (good discrimination)
- **Balanced accuracy:** 0.61
- **Precision (predicting losses):** 0.68
- **Recall (catching losses):** 0.61 (improved +2% from baseline)

### Data Leakage Prevention ✓

All temporal features are lagged by 1 period:
- Brick parameters: shifted 1 bar
- **ALL 30 gamma/wall features:** shifted 1 bar
- No future information used
- Temporal splitting only

### Timing

- **Data loading:** 1.1 seconds (188 files)
- **Feature engineering:** 1.4 seconds (214 features)
- **Model training:** 37.2 seconds (300 trees)
- **Total:** ~40 seconds

### Why Training Takes 40 Seconds

The training time is legitimate and optimized:

1. **Parallel Processing (8 cores @ 557% CPU)**
   - Random Forest uses all available cores
   - 231.97s user time / 557% CPU = 42s wall time
   - Efficient sklearn parallelization

2. **Large Feature Set (214 features)**
   - 144 baseline features
   - +70 comprehensive gamma/wall features
   - Each tree evaluates feature splits

3. **Large Dataset (58,638 training samples)**
   - 83,770 total trades
   - 300 decision trees
   - Per-tree: ~200 samples × 214 features

## Architecture

### Modular Design (60 files)

**Benefits:**
- Single responsibility per module
- Easy to test and extend
- Team-friendly (7+ developers)
- Clear separation of concerns

**Key Modules:**
```
src/
├── features/v18_pipeline.py        # Main orchestrator
├── features/gamma_wall_features.py # Comprehensive gamma/wall features
├── data/splitters.py               # Temporal splitting
├── data/leakage_check.py           # Validation
├── models/random_forest.py         # RF training
└── metrics/pnl.py                  # PnL evaluation
```

## Development

### Requirements

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### Training Strategies

The project includes multiple training approaches for different use cases:

#### 1. Simple Temporal Split (train_all_data.py)
```bash
python3 train_all_data.py
```
- **Strategy:** 70% train / 30% test
- **Use case:** Quick testing, standard evaluation
- **Time:** ~40 seconds
- **Best for:** Getting started, baseline performance

#### 2. Global Temporal Split (train_global_temporal.py)
```bash
python3 train_global_temporal.py
```
- **Strategy:** Merge all tickers → Sort by time → 60/20/20 split
- **Use case:** Learning cross-ticker patterns
- **Benefits:**
  - Large training set
  - Cross-ticker generalization
  - Validation set for hyperparameter tuning
- **Best for:** Production models, ensemble training

#### 3. Per-Ticker Temporal (train_per_ticker_temporal.py)
```bash
python3 train_per_ticker_temporal.py
```
- **Strategy:** Split each ticker 60/20/20 → Merge splits
- **Use case:** Preserving per-ticker temporal integrity
- **Benefits:**
  - Each ticker maintains chronological order
  - Better for sector analysis
  - Prevents data leakage across tickers
- **Best for:** Sector-specific models, time-series integrity

#### 4. Per-Sector Models (train_per_sector.py)
```bash
python3 train_per_sector.py
```
- **Strategy:** Train one model per sector (11 total)
- **Use case:** Sector-specific patterns
- **Benefits:**
  - Specialized models per sector
  - Identify which sectors are more predictable
  - Compare sector performance
- **Best for:** Sector rotation strategies, specialized trading

#### 5. Fast Test (train_fast.py)
```bash
python3 train_fast.py
```
- **Strategy:** 20 files only, quick iteration
- **Use case:** Development, feature testing
- **Time:** ~3 seconds
- **Best for:** Rapid prototyping

### Run Pipeline Validation
```bash
python3 test_full_pipeline.py
```

### Which Training Strategy Should I Use?

| Strategy | Train/Val/Test | Use Case | Pros | Cons |
|----------|---------------|----------|------|------|
| **Simple Temporal** | 70/30 | Quick baseline | Fast, simple | No validation set |
| **Global Temporal** | 60/20/20 | Production | Cross-ticker learning, val set | May mix ticker chronologies |
| **Per-Ticker Temporal** | 60/20/20 per ticker | Sector analysis | Preserves ticker integrity | More complex |
| **Per-Sector** | 70/30 per sector | Specialized | Sector-specific models | 11 models to manage |
| **Fast Test** | 70/30 (20 files) | Development | Very fast iteration | Small dataset |

**Recommendations:**
- **Starting out?** Use `train_all_data.py` (simple, fast)
- **Production deployment?** Use `train_global_temporal.py` (validation set, robust)
- **Sector-specific trading?** Use `train_per_sector.py` (specialized models)
- **Time-series purist?** Use `train_per_ticker_temporal.py` (strict temporal integrity)
- **Feature development?** Use `train_fast.py` (quick iterations)

### Add Custom Features

```python
# src/features/custom.py
def build_custom_features(df):
    features = pd.DataFrame(index=df.index)
    features['custom_ratio'] = df['col_a'] / (df['col_b'] + 1e-6)
    return features

# Update v18_pipeline.py
from .custom import build_custom_features
# Add to pipeline
```

## Results Interpretation

### AUC-ROC: 0.6926

- **Random baseline:** 0.50
- **Current model:** 0.69
- **Improvement:** +38% over random
- **Classification:** "Good" (0.6-0.7 range)

### Feature Importance

**reversal_bricks_no_delay** (37.53%):
- Still dominant but less concentrated (was 40.76%)
- Indicates reversal patterns are strong predictors
- Now complemented by gamma/wall features

**leverage_divergence** (12.42%):
- Second most important
- Risk metric showing strong signal

**Gamma/Wall features now in top 15:**
- call_wall_strike_perc_exp_mean (1.10%)
- wall_spread interactions (1.04%, 0.93%)
- put_wall_strike_perc_exp_mean (0.97%)
- Option market structure is predictive!

### Class Balance

- **Wins:** 35,895 (42.8%)
- **Losses:** 47,875 (57.2%)
- **Strategy:** class_weight='balanced' handles imbalance

### Why Recall Improved (+2%)

Better at catching losses (0.59 → 0.61):
- Wall spread captures risk zones
- Call/put wall compression indicates trapped positions
- GEX metrics identify dealer hedging pressure
- Fewer missed loss signals = better real-world performance

## Production Ready ✓

**Status:** Ready for deployment

- ✓ 83,770 trades processed
- ✓ 214 features engineered (144 baseline + 70 gamma/wall)
- ✓ 0.69 AUC-ROC achieved
- ✓ 40-second training time (parallelized)
- ✓ Comprehensive gamma/wall integration
- ✓ Improved recall for loss detection
- ✓ Modular, tested codebase
- ✓ Team-ready architecture

## Next Steps

**To improve performance:**

1. **Hyperparameter tuning:**
   - Grid search n_estimators, max_depth
   - Try max_features variations
   - Optimize min_samples_leaf

2. **Feature engineering:**
   - Add more wall spread interactions
   - Create sector-specific gamma features
   - Try different lag periods (2, 3 periods)
   - Combine GEX with volatility metrics

3. **Model ensemble:**
   - Combine RF + XGBoost
   - Use stacking/voting
   - Add neural network layer

4. **Data expansion:**
   - Add more historical data
   - Include additional tickers
   - Cross-sector validation

## Branch Structure

- **main:** Production-ready stable code
- **dev:** Active development (current branch)
- **feature/*:** Feature branches created from dev

## License

Proprietary - NuFintech

---

**Last Updated:** 2025-11-30
**Version:** 2.0
**Features:** 214 (144 baseline + 70 gamma/wall)
**AUC-ROC:** 0.6926
**Recall:** 0.61 (improved!)
**Status:** Production Ready ✓
