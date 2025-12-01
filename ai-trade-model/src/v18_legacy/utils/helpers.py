"""
Utility Helper Functions
========================

This module contains general utility functions used across the pipeline.
"""

import os
import re
from typing import Optional
import pandas as pd


def ensure_dir(path: str) -> None:
    """Create directory if it doesn't exist."""
    os.makedirs(path, exist_ok=True)


def parse_symbol_from_filename(path: str) -> Optional[str]:
    """
    Extract ticker symbol from filename.

    Example: "long_technology_AAPL_main_trades.csv" -> "AAPL"
    """
    m = re.search(r'_([A-Z]+)_', os.path.basename(path))
    return m.group(1) if m else None


def safe_read_csv(path: str) -> pd.DataFrame:
    """
    Safely read CSV file.

    Returns empty DataFrame if file doesn't exist or is empty.
    """
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
        return df if not df.empty else pd.DataFrame()
    except Exception:
        return pd.DataFrame()
