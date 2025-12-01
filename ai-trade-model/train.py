#!/usr/bin/env python
"""
Main training script for trade loss prediction model.

Example usage:
    python train.py --config configs/baseline.yaml
"""

import argparse
import logging
from pathlib import Path
import yaml

# Local imports
from src.utils.logging_config import setup_logging
from src.data.loader import load_trade_data
from src.data.preprocessor import preprocess_data, temporal_split, check_data_leakage
from src.features.engineering import build_features
from src.models.random_forest import train_random_forest
from src.models.xgboost_model import train_xgboost
from src.models.model_registry import ModelRegistry
from src.evaluation.metrics import calculate_metrics, print_metrics_report, youden_threshold

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main(config_path: str):
    """
    Main training pipeline.

    Args:
        config_path: Path to configuration YAML file
    """
    # Load configuration
    config = load_config(config_path)

    # Setup logging
    setup_logging(
        level=config.get('logging', {}).get('level', 'INFO'),
        log_file=config.get('logging', {}).get('file', None)
    )

    logger.info("=" * 60)
    logger.info("STARTING TRAINING PIPELINE")
    logger.info("=" * 60)

    # 1. Load data
    logger.info("Step 1: Loading data...")
    data_config = config['data']
    df = load_trade_data(data_config['path'])

    # 2. Preprocess
    logger.info("Step 2: Preprocessing...")
    df = preprocess_data(df, sort_by='entry_date')

    # 3. Build features
    logger.info("Step 3: Feature engineering...")
    df = build_features(df)

    # 4. Prepare features and target
    logger.info("Step 4: Preparing features and target...")

    # Drop forbidden columns
    forbidden = ['pnl', 'exit_cost', 'exit_date', 'trade_id', 'name', 'symbol', 'strategy']
    df = df.drop(columns=[c for c in forbidden if c in df.columns], errors='ignore')

    # Separate features and target
    y = df['label']
    X = df.drop(columns=['label', 'entry_date'], errors='ignore')

    # Check for data leakage
    check_data_leakage(X)

    # Drop NaN rows
    valid_idx = X.notna().all(axis=1) & y.notna()
    X = X[valid_idx]
    y = y[valid_idx]

    logger.info(f"Final dataset: {len(X)} rows, {len(X.columns)} features")

    # 5. Temporal split
    logger.info("Step 5: Temporal splitting...")
    split_config = config.get('split', {})
    train_pct = split_config.get('train', 0.6)
    val_pct = split_config.get('val', 0.2)
    test_pct = split_config.get('test', 0.2)

    # Combine X and y for splitting
    df_combined = X.copy()
    df_combined['label'] = y

    train_df, val_df, test_df = temporal_split(
        df_combined,
        train_pct=train_pct,
        val_pct=val_pct,
        test_pct=test_pct,
        time_column=None  # Already dropped entry_date
    )

    # Split back into X and y
    X_train = train_df.drop(columns=['label'])
    y_train = train_df['label']
    X_val = val_df.drop(columns=['label'])
    y_val = val_df['label']
    X_test = test_df.drop(columns=['label'])
    y_test = test_df['label']

    logger.info(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # 6. Train model
    logger.info("Step 6: Training model...")
    model_config = config['model']
    model_type = model_config.get('type', 'random_forest')

    if model_type == 'random_forest':
        model = train_random_forest(
            X_train, y_train,
            params=model_config.get('params')
        )
    elif model_type == 'xgboost':
        model = train_xgboost(
            X_train, y_train,
            X_val, y_val,
            params=model_config.get('params')
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    # 7. Evaluate
    logger.info("Step 7: Evaluating model...")

    # Predict
    y_proba_test = model.predict_proba(X_test)[:, 1]

    # Find optimal threshold
    threshold = youden_threshold(y_test, y_proba_test)
    y_pred_test = (y_proba_test >= threshold).astype(int)

    # Calculate metrics
    metrics = calculate_metrics(y_test, y_pred_test, y_proba_test)

    # Print report
    print_metrics_report(metrics)

    # 8. Save model
    logger.info("Step 8: Saving model...")
    output_config = config.get('output', {})
    model_name = output_config.get('model_name', 'model')

    registry = ModelRegistry(output_config.get('model_dir', 'models'))
    registry.save_model(
        model,
        model_name,
        metadata={
            'metrics': metrics,
            'config': config,
            'threshold': threshold,
            'features': list(X_train.columns)
        },
        overwrite=True
    )

    logger.info("=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train trade loss prediction model')
    parser.add_argument('--config', type=str, required=True,
                       help='Path to configuration YAML file')

    args = parser.parse_args()

    main(args.config)
