"""
Model registry for saving and loading models.
"""

import joblib
from pathlib import Path
from typing import Any, Dict, Optional
import json
import logging

logger = logging.getLogger(__name__)


class ModelRegistry:
    """
    Manages saving and loading of trained models.

    Example:
        >>> registry = ModelRegistry('models/')
        >>> registry.save_model(model, 'rf_v1', metadata={'auc': 0.75})
        >>> loaded_model = registry.load_model('rf_v1')
    """

    def __init__(self, base_dir: str = 'models'):
        """
        Initialize model registry.

        Args:
            base_dir: Base directory for saving models
        """
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def save_model(
        self,
        model: Any,
        name: str,
        metadata: Optional[Dict] = None,
        overwrite: bool = False
    ) -> Path:
        """
        Save model to disk.

        Args:
            model: Trained model object
            name: Model name (without extension)
            metadata: Optional metadata to save alongside model
            overwrite: Whether to overwrite existing model

        Returns:
            Path to saved model

        Raises:
            FileExistsError: If model exists and overwrite=False
        """
        model_path = self.base_dir / f"{name}.pkl"
        metadata_path = self.base_dir / f"{name}_metadata.json"

        if model_path.exists() and not overwrite:
            raise FileExistsError(
                f"Model '{name}' already exists. Set overwrite=True to replace."
            )

        # Save model
        joblib.dump(model, model_path)
        logger.info(f"Model saved to {model_path}")

        # Save metadata if provided
        if metadata:
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            logger.info(f"Metadata saved to {metadata_path}")

        return model_path

    def load_model(self, name: str) -> Any:
        """
        Load model from disk.

        Args:
            name: Model name (without extension)

        Returns:
            Loaded model object

        Raises:
            FileNotFoundError: If model doesn't exist
        """
        model_path = self.base_dir / f"{name}.pkl"

        if not model_path.exists():
            raise FileNotFoundError(f"Model '{name}' not found at {model_path}")

        model = joblib.load(model_path)
        logger.info(f"Model loaded from {model_path}")

        return model

    def load_metadata(self, name: str) -> Optional[Dict]:
        """
        Load model metadata.

        Args:
            name: Model name

        Returns:
            Metadata dictionary or None if not found
        """
        metadata_path = self.base_dir / f"{name}_metadata.json"

        if not metadata_path.exists():
            logger.warning(f"No metadata found for model '{name}'")
            return None

        with open(metadata_path, 'r') as f:
            metadata = json.load(f)

        logger.info(f"Metadata loaded for model '{name}'")
        return metadata

    def list_models(self) -> list:
        """
        List all saved models.

        Returns:
            List of model names
        """
        models = [p.stem for p in self.base_dir.glob("*.pkl")]
        logger.info(f"Found {len(models)} models: {models}")
        return models
