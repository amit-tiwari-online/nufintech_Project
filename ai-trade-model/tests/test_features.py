"""
Tests for feature engineering modules.
"""

import pytest
import pandas as pd
import numpy as np
from src.features.engineering import build_lagged_features, build_features


class TestLaggedFeatures:
    """Test suite for lagged feature generation."""

    @pytest.fixture
    def sample_data(self):
        """Create sample time-series data."""
        return pd.DataFrame({
            'entry_date': pd.date_range('2024-01-01', periods=20),
            'symbol': ['AAPL'] * 20,
            'net_gex': np.random.randn(20),
            'entry_cost': np.random.uniform(100, 200, 20)
        })

    def test_lag_creates_columns(self, sample_data):
        """Test that lagging creates expected columns."""
        result = build_lagged_features(sample_data, ['net_gex'], lags=[1, 5, 10])

        assert 'net_gex_lag1' in result.columns
        assert 'net_gex_lag5' in result.columns
        assert 'net_gex_lag10' in result.columns

    def test_lag1_shifts_correctly(self, sample_data):
        """Test that lag=1 shifts values by 1 period."""
        result = build_lagged_features(sample_data, ['net_gex'], lags=[1])

        # First value should be NaN
        assert pd.isna(result['net_gex_lag1'].iloc[0])

        # Second value should be first original value
        assert result['net_gex_lag1'].iloc[1] == sample_data['net_gex'].iloc[0]

        # Third value should be second original value
        assert result['net_gex_lag1'].iloc[2] == sample_data['net_gex'].iloc[1]

    def test_no_data_leakage(self, sample_data):
        """Test that lagged features don't use future data."""
        result = build_lagged_features(sample_data, ['net_gex'], lags=[1])

        # For each row i, lag1 should equal original row i-1
        for i in range(1, len(result)):
            assert result['net_gex_lag1'].iloc[i] == sample_data['net_gex'].iloc[i-1]

    def test_invalid_lag_raises_error(self, sample_data):
        """Test that invalid lag values raise ValueError."""
        with pytest.raises(ValueError):
            build_lagged_features(sample_data, ['net_gex'], lags=[0])

        with pytest.raises(ValueError):
            build_lagged_features(sample_data, ['net_gex'], lags=[-1])

    def test_missing_column_raises_error(self, sample_data):
        """Test that missing columns raise KeyError."""
        with pytest.raises(KeyError):
            build_lagged_features(sample_data, ['nonexistent_column'], lags=[1])

    def test_multiple_columns(self, sample_data):
        """Test lagging multiple columns."""
        result = build_lagged_features(
            sample_data,
            ['net_gex', 'entry_cost'],
            lags=[1]
        )

        assert 'net_gex_lag1' in result.columns
        assert 'entry_cost_lag1' in result.columns
