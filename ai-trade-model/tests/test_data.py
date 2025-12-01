"""
Tests for data loading and preprocessing.
"""

import pytest
import pandas as pd
import numpy as np
from src.data.preprocessor import temporal_split, check_data_leakage


class TestTemporalSplit:
    """Test suite for temporal splitting."""

    @pytest.fixture
    def sample_data(self):
        """Create sample time-ordered data."""
        return pd.DataFrame({
            'entry_date': pd.date_range('2024-01-01', periods=100),
            'feature1': np.random.randn(100),
            'label': np.random.randint(0, 2, 100)
        })

    def test_split_percentages(self, sample_data):
        """Test that split produces correct sizes."""
        train, val, test = temporal_split(sample_data, 0.6, 0.2, 0.2)

        assert len(train) == 60
        assert len(val) == 20
        assert len(test) == 20

    def test_temporal_ordering(self, sample_data):
        """Test that splits maintain temporal order."""
        train, val, test = temporal_split(sample_data, 0.6, 0.2, 0.2)

        # Latest train date should be before earliest val date
        assert train['entry_date'].max() < val['entry_date'].min()

        # Latest val date should be before earliest test date
        assert val['entry_date'].max() < test['entry_date'].min()

    def test_invalid_percentages(self, sample_data):
        """Test that invalid percentages raise error."""
        with pytest.raises(ValueError):
            temporal_split(sample_data, 0.5, 0.3, 0.3)  # Sum > 1.0

    def test_unsorted_data_raises_error(self):
        """Test that unsorted data raises error."""
        # Create unsorted data
        df = pd.DataFrame({
            'entry_date': pd.to_datetime(['2024-01-03', '2024-01-01', '2024-01-02']),
            'feature1': [1, 2, 3],
            'label': [0, 1, 0]
        })

        with pytest.raises(ValueError):
            temporal_split(df, 0.6, 0.2, 0.2)


class TestDataLeakage:
    """Test suite for data leakage detection."""

    def test_no_leakage(self):
        """Test that valid features pass check."""
        X = pd.DataFrame({
            'brick_size': [1, 2, 3],
            'margin': [0.1, 0.2, 0.3],
            'net_gex_lag1': [100, 200, 300]
        })

        # Should not raise error
        check_data_leakage(X)

    def test_forbidden_features_detected(self):
        """Test that forbidden features are detected."""
        X = pd.DataFrame({
            'brick_size': [1, 2, 3],
            'pnl': [10, -5, 20]  # Forbidden!
        })

        with pytest.raises(ValueError, match="LEAKAGE DETECTED"):
            check_data_leakage(X)

    def test_multiple_forbidden_features(self):
        """Test detection of multiple forbidden features."""
        X = pd.DataFrame({
            'brick_size': [1, 2, 3],
            'pnl': [10, -5, 20],  # Forbidden!
            'exit_cost': [100, 95, 110]  # Forbidden!
        })

        with pytest.raises(ValueError, match="LEAKAGE DETECTED"):
            check_data_leakage(X)
