# Training Strategy Guide

This document describes all available training strategies in the AI Trade Model pipeline.

## Overview

The project provides **5 different training strategies** to accommodate various use cases, from quick prototyping to production deployment.

## Training Strategies

### 1. Simple Temporal Split ✓ RECOMMENDED FOR BEGINNERS

**File:** `train_all_data.py`

**Strategy:**
- Load all 188 files
- Merge all data
- Sort by time
- Split: 70% train / 30% test

**Use Cases:**
- Getting started with the project
- Quick baseline performance evaluation
- Standard model training

**Characteristics:**
- Training time: ~40 seconds
- Total samples: 83,770 trades
- Features: 214 (144 baseline + 70 gamma/wall)
- Current AUC-ROC: 0.6926

**Pros:**
- Fast and simple
- Easy to understand
- Good baseline performance

**Cons:**
- No validation set for hyperparameter tuning
- All data mixed together

---

### 2. Global Temporal Split ✓ RECOMMENDED FOR PRODUCTION

**File:** `train_global_temporal.py`

**Strategy:**
- Load all 188 files
- Merge all tickers first
- Sort by timestamp globally
- Split: 60% train / 20% validation / 20% test

**Use Cases:**
- Production model deployment
- Hyperparameter tuning (using validation set)
- Cross-ticker pattern learning
- Ensemble model training

**Characteristics:**
- Training time: ~45-50 seconds
- Has validation set for tuning
- Large training set (60% of data)

**Pros:**
- Validation set for hyperparameter optimization
- Largest training set
- Cross-ticker generalization
- Industry-standard 60/20/20 split

**Cons:**
- May mix chronologies across different tickers
- Slightly more complex than simple split

**When to use:**
- Final production models
- Grid search / hyperparameter optimization
- When you need validation metrics

---

### 3. Per-Ticker Temporal Split ✓ RECOMMENDED FOR TIME-SERIES PURISTS

**File:** `train_per_ticker_temporal.py`

**Strategy:**
- Load all 188 files (one per ticker)
- For EACH ticker: split 60/20/20 by time
- Merge all train portions together
- Merge all validation portions together
- Merge all test portions together

**Use Cases:**
- Strict temporal integrity requirements
- Sector-level analysis
- Per-ticker backtesting validation
- Time-series research

**Characteristics:**
- Training time: ~60-70 seconds (builds features per ticker)
- Processes 188 unique tickers
- Preserves chronological order per ticker

**Pros:**
- Each ticker maintains perfect temporal order
- No data leakage across tickers
- Better for sector analysis
- Scientifically rigorous

**Cons:**
- Slower (processes each ticker separately)
- More complex implementation
- May have uneven sector representation in splits

**When to use:**
- Academic/research projects
- When temporal integrity is critical
- Sector-specific strategy development

---

### 4. Per-Sector Models ✓ RECOMMENDED FOR SECTOR ROTATION

**File:** `train_per_sector.py`

**Strategy:**
- Train ONE MODEL PER SECTOR (11 total)
- Each sector: 70% train / 30% test
- Technology, Financials, Healthcare, Energy, etc.

**Use Cases:**
- Sector rotation strategies
- Identifying most/least predictable sectors
- Specialized trading strategies
- Sector performance comparison

**Characteristics:**
- Training time: ~3-4 minutes (11 models)
- 11 separate models
- Per-sector feature importance

**Pros:**
- Sector-specific patterns captured
- Identify which sectors are predictable
- Can deploy different models per sector
- Useful for sector rotation

**Cons:**
- 11 models to manage
- Longer training time
- Need to pick correct model at inference

**When to use:**
- Sector-focused trading
- Want to compare sector predictability
- Building sector rotation strategy

**Example Output:**
```
Sector Performance Summary:
Sector                    Trades    AUC-ROC Status
----------------------------------------------------------
technology                12,543     0.7234 ✓ Good
financials                 9,821     0.6891 ✓ Good
healthcare                 8,432     0.6523 ○ Fair
...

AVERAGE                        -     0.6892
```

---

### 5. Fast Test ✓ RECOMMENDED FOR DEVELOPMENT

**File:** `train_fast.py`

**Strategy:**
- Load ONLY 20 files (first 20 from all sectors)
- Merge data
- Split: 70% train / 30% test

**Use Cases:**
- Feature development
- Quick iteration during coding
- Testing new features
- Debugging

**Characteristics:**
- Training time: ~3 seconds
- Small dataset (~10,000 trades)
- Same pipeline as full training

**Pros:**
- Very fast iteration
- Same code as production
- Good for development

**Cons:**
- Small dataset
- Lower performance
- Not for evaluation

**When to use:**
- Adding new features
- Testing code changes
- Rapid prototyping
- Development phase

---

## Comparison Table

| Strategy | Time | Train/Val/Test | Samples | AUC-ROC | Validation Set | Use Case |
|----------|------|----------------|---------|---------|----------------|----------|
| Simple Temporal | 40s | 70/30 | 58k/25k | 0.6926 | ✗ | Quick baseline |
| Global Temporal | 50s | 60/20/20 | 50k/17k/17k | ~0.69 | ✓ | Production |
| Per-Ticker Temporal | 70s | 60/20/20 | 50k/17k/17k | ~0.69 | ✓ | Research |
| Per-Sector | 240s | 70/30 × 11 | Varies | 0.65-0.72 | ✗ | Sector trading |
| Fast Test | 3s | 70/30 | 7k/3k | ~0.56 | ✗ | Development |

## Decision Tree

```
What's your goal?

├─ Just getting started?
│  └─ Use: train_all_data.py (simple, fast)
│
├─ Production deployment?
│  ├─ Need hyperparameter tuning?
│  │  └─ Use: train_global_temporal.py (has validation set)
│  └─ Strict time-series integrity required?
│     └─ Use: train_per_ticker_temporal.py
│
├─ Sector-specific trading?
│  └─ Use: train_per_sector.py (11 models)
│
└─ Developing new features?
   └─ Use: train_fast.py (3 seconds)
```

## How They All Use the Same Pipeline

All 5 strategies use the SAME V18 feature pipeline:
- Same 214 features (144 baseline + 70 gamma/wall)
- Same data leakage prevention (1-period lag)
- Same Random Forest configuration
- Same evaluation metrics

**Only difference:** How data is split and organized!

## Performance Expectations

**AUC-ROC Ranges:**
- Global Temporal: 0.68-0.70
- Per-Ticker Temporal: 0.68-0.70
- Simple Temporal: 0.69 (current)
- Per-Sector: 0.65-0.72 (varies by sector)
- Fast Test: 0.55-0.60 (small data)

## Best Practices

1. **Development:** Use `train_fast.py` for quick iterations
2. **Testing:** Use `train_all_data.py` for baseline
3. **Production:** Use `train_global_temporal.py` with validation
4. **Research:** Use `train_per_ticker_temporal.py` for rigor
5. **Sector Trading:** Use `train_per_sector.py` for specialization

## Next Steps

After choosing a training strategy:

1. Run the script
2. Check AUC-ROC on test/validation set
3. Analyze feature importance
4. Tune hyperparameters (if using validation set)
5. Deploy to production

---

**Last Updated:** 2025-11-30
**Version:** 2.0
**Strategies:** 5 (Simple, Global, Per-Ticker, Per-Sector, Fast)
