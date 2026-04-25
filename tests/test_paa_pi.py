"""Unit tests for the PAA PI controller (paa_pi.py)."""
import jax
import pytest

jax.config.update("jax_enable_x64", True)

from penicillin_gym.sim.constants import (
    PAA_PI_SETPOINT, PAA_PI_KP, PAA_PI_TI, PAA_PI_TD, PAA_PI_HOLDOFF_H,
    PAA_PI_FPAA_MIN, PAA_PI_FPAA_MAX, PAA_PI_D_DELAY_STEPS,
)
from penicillin_gym.sim.control.paa_pi import (
    PAAPIConfig,
    resolve_paa_config,
    compute_fpaa,
)


# --------------------------- resolve_paa_config ---------------------------


class TestResolvePaaConfig:
    def test_all_none_uses_constants(self):
        cfg = resolve_paa_config()
        assert cfg.setpoint == PAA_PI_SETPOINT
        assert cfg.kp == PAA_PI_KP
        assert cfg.ti == PAA_PI_TI
        assert cfg.td == PAA_PI_TD
        assert cfg.holdoff_h == PAA_PI_HOLDOFF_H
        assert cfg.fpaa_min == PAA_PI_FPAA_MIN
        assert cfg.fpaa_max == PAA_PI_FPAA_MAX
        assert cfg.error_source == "predicted"
        assert cfg.d_source == "predicted"
        assert cfg.d_delay_steps == PAA_PI_D_DELAY_STEPS

    def test_explicit_values_pass_through(self):
        cfg = resolve_paa_config(
            setpoint=900.0, kp=0.5, ti=1.0, td=0.1, holdoff_h=10.0,
            error_source="true", d_source="true", d_delay_steps=0,
        )
        assert cfg.setpoint == 900.0
        assert cfg.kp == 0.5
        assert cfg.ti == 1.0
        assert cfg.td == 0.1
        assert cfg.holdoff_h == 10.0
        assert cfg.error_source == "true"
        assert cfg.d_source == "true"
        assert cfg.d_delay_steps == 0

    def test_invalid_error_source_raises(self):
        with pytest.raises(ValueError, match="paa_error_source"):
            resolve_paa_config(error_source="oracle")  # type: ignore[arg-type]

    def test_invalid_d_source_raises(self):
        with pytest.raises(ValueError, match="paa_d_source"):
            resolve_paa_config(d_source="filtered")  # type: ignore[arg-type]

    def test_d_delay_steps_out_of_range_raises(self):
        with pytest.raises(ValueError, match="paa_d_delay_steps"):
            resolve_paa_config(d_delay_steps=2)
        with pytest.raises(ValueError, match="paa_d_delay_steps"):
            resolve_paa_config(d_delay_steps=-1)
