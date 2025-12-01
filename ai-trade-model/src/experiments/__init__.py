"""
Experiments Package
==================

This package provides comprehensive experiment management for ML models:
- Test grouping strategies
- Per-sector experiments
- Temporal split experiments
- Artifact generation
"""

from .test_groups import TEST_GROUPS, get_test_group_info
from .sector_loader import load_top_stocks_per_sector, get_top_n_from_other_sectors

__all__ = [
    'TEST_GROUPS',
    'get_test_group_info',
    'load_top_stocks_per_sector',
    'get_top_n_from_other_sectors',
]
