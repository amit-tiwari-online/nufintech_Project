"""
V18 Modular ML Pipeline
=======================

A modular, maintainable machine learning pipeline for trade loss prediction.

Main components:
- config: Configuration and constants
- data: Data loading and splitting
- features: Feature engineering and selection
- models: Model training and evaluation
- metrics: Performance metrics calculation
- visualization: Plotting functions
- utils: Helper utilities

Example usage:
-------------
```python
from v18_modular.data import load_ticker_data
from v18_modular.features import build_features, build_label
from v18_modular.models import fit_rf

# Load data
df = load_ticker_data('AAPL', 'Technology')

# Build features
X = build_features(df)
y = build_label(df['pnl'])

# Train model
model = fit_rf(X, y)
```
"""

__version__ = '18.0.0'
__author__ = 'Trade Loss Prediction Team'

# Import main components for easy access
from . import config
from . import data
from . import features
from . import models
from . import metrics
from . import visualization
from . import utils

__all__ = [
    'config',
    'data',
    'features',
    'models',
    'metrics',
    'visualization',
    'utils',
]
