"""
Feature selection utilities.
"""

import pandas as pd
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)


def select_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    method: str = 'kbest',
    k: int = 50
) -> tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """
    Select top K features based on statistical tests.

    Args:
        X_train: Training features
        y_train: Training labels
        X_test: Test features
        method: Selection method ('kbest', 'mutual_info')
        k: Number of features to select

    Returns:
        Tuple of (X_train_selected, X_test_selected, selected_features)

    Example:
        >>> X_tr, X_te, features = select_features(X_train, y_train, X_test, k=30)
    """
    if method == 'kbest':
        selector = SelectKBest(f_classif, k=k)
    elif method == 'mutual_info':
        selector = SelectKBest(mutual_info_classif, k=k)
    else:
        raise ValueError(f"Unknown method: {method}")

    # Fit on training data only
    selector.fit(X_train, y_train)

    # Transform both train and test
    X_train_selected = selector.transform(X_train)
    X_test_selected = selector.transform(X_test)

    # Get selected feature names
    selected_features = X_train.columns[selector.get_support()].tolist()

    logger.info(f"Selected {k} features using {method}")
    logger.info(f"Top 10 features: {selected_features[:10]}")

    # Convert back to DataFrame
    X_train_df = pd.DataFrame(X_train_selected, columns=selected_features,
                               index=X_train.index)
    X_test_df = pd.DataFrame(X_test_selected, columns=selected_features,
                              index=X_test.index)

    return X_train_df, X_test_df, selected_features


def get_feature_importance(
    model,
    feature_names: List[str],
    top_n: int = 20
) -> pd.DataFrame:
    """
    Extract feature importance from trained model.

    Args:
        model: Trained model with feature_importances_ attribute
        feature_names: List of feature names
        top_n: Number of top features to return

    Returns:
        DataFrame with features and importance scores

    Example:
        >>> importance = get_feature_importance(model, X.columns, top_n=20)
    """
    if not hasattr(model, 'feature_importances_'):
        raise ValueError("Model doesn't have feature_importances_ attribute")

    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    logger.info(f"Top {top_n} most important features:")
    for idx, row in importance_df.head(top_n).iterrows():
        logger.info(f"  {row['feature']}: {row['importance']:.4f}")

    return importance_df.head(top_n)
