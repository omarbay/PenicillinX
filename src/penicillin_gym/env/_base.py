"""Base class for penicillin_gym.env services.

Provides shared error handling, logging, and DataFrame validation
used by analytics, economics, and harvest services.
"""

from __future__ import annotations

import logging
from abc import ABC
from typing import ClassVar

import pandas as pd


class ServiceError(ValueError):
    """Raised when a service receives invalid or unusable input data.

    Subclasses ValueError so callers can catch either.
    """


class BaseService(ABC):
    """Mixin providing shared logging and input validation for services.

    Usage::

        class AnalyticsService(BaseService):
            logger = logging.getLogger(__name__)

            @classmethod
            def compute_something(cls, df: pd.DataFrame):
                cls._require_dataframe(df, min_rows=2, name="batch history")
                ...
    """

    logger: ClassVar[logging.Logger] = logging.getLogger(__name__)

    @classmethod
    def _require_dataframe(
        cls,
        df: pd.DataFrame,
        *,
        min_rows: int = 1,
        name: str = "DataFrame",
    ) -> None:
        """Raise ServiceError if df is None, empty, or has too few rows.

        Args:
            df: DataFrame to check.
            min_rows: Minimum required rows (default 1).
            name: Human-readable name for error messages.
        """
        if df is None or not isinstance(df, pd.DataFrame):
            raise ServiceError(f"{name} must be a pandas DataFrame, got {type(df).__name__}")
        if len(df) < min_rows:
            raise ServiceError(
                f"{name} must have at least {min_rows} row(s), got {len(df)}"
            )

    @classmethod
    def _require_positive(cls, value: float, name: str) -> None:
        """Raise ServiceError if value is not strictly positive."""
        if value <= 0:
            raise ServiceError(f"{name} must be > 0, got {value}")

    @classmethod
    def _require_finite(cls, value: float, name: str) -> None:
        """Raise ServiceError if value is NaN or infinite."""
        import math
        if not math.isfinite(value):
            raise ServiceError(f"{name} must be finite, got {value}")
