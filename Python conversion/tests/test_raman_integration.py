"""Scan-integration tests for Raman + PLS."""
from __future__ import annotations
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from indpensim.core.types import BatchData


class TestBatchDataRamanFields:
    def test_has_raman_spec_field(self):
        fields = BatchData.__dataclass_fields__ if hasattr(BatchData, "__dataclass_fields__") \
                 else set(dir(BatchData))
        assert "Raman_Spec" in fields

    def test_has_paa_pred_field(self):
        fields = BatchData.__dataclass_fields__ if hasattr(BatchData, "__dataclass_fields__") \
                 else set(dir(BatchData))
        assert "PAA_pred" in fields

    def test_raman_spec_is_2d(self):
        """Raman_Spec.y should be shape (N, 2200) after BatchData.create."""
        b = BatchData.create(h=0.2, T=230.0)
        assert b.Raman_Spec.y.shape == (int(230.0 / 0.2), 2200)

    def test_paa_pred_is_1d(self):
        b = BatchData.create(h=0.2, T=230.0)
        assert b.PAA_pred.y.shape == (int(230.0 / 0.2),)
