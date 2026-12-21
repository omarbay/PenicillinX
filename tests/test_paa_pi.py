"""Unit tests for the PAA PI controller (paa_pi.py)."""
import jax
import pytest


from penicillinx.sim.constants import (
    PAA_PI_SETPOINT, PAA_PI_KP, PAA_PI_TI, PAA_PI_TD, PAA_PI_HOLDOFF_H,
    PAA_PI_FPAA_MIN, PAA_PI_FPAA_MAX, PAA_PI_D_DELAY_STEPS,
)
from penicillinx.sim.control.paa_pi import (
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


# --------------------------- compute_fpaa ---------------------------


# A history tuple is (k-1, k-2, k-3, k-4); slot 0 is most recent.
# Helper: histories at the setpoint produce zero error and stationary D.
def _hist_at(value: float):
    return (value, value, value, value)


class TestComputeFpaa:
    def _base_config(self, **overrides):
        kwargs = dict(
            setpoint=1250.0, kp=0.1, ti=0.5, td=0.0, holdoff_h=25.0,
            error_source="predicted", d_source="predicted", d_delay_steps=1,
        )
        kwargs.update(overrides)
        return resolve_paa_config(**kwargs)

    def test_holdoff_returns_sbc(self):
        cfg = self._base_config()
        out = compute_fpaa(
            t_now=10.0, h=0.2, fpaa_sbc=5.0, fpaa_prev=4.0,
            paa_pred_hist=_hist_at(1100.0), paa_true_hist=_hist_at(1100.0),
            config=cfg,
        )
        assert out == 5.0

    def test_activates_at_holdoff_boundary(self):
        cfg = self._base_config()
        # At t_now == holdoff_h the PI is active (the >= boundary).
        out = compute_fpaa(
            t_now=25.0, h=0.2, fpaa_sbc=5.0, fpaa_prev=4.0,
            paa_pred_hist=_hist_at(1250.0), paa_true_hist=_hist_at(1250.0),
            config=cfg,
        )
        # Steady state at the setpoint: error=0, prev_error=0 → u = u_prev.
        assert out == pytest.approx(4.0, abs=1e-9)

    def test_steady_state_returns_uprev(self):
        cfg = self._base_config()
        out = compute_fpaa(
            t_now=50.0, h=0.2, fpaa_sbc=999.0, fpaa_prev=7.5,
            paa_pred_hist=_hist_at(1250.0), paa_true_hist=_hist_at(1250.0),
            config=cfg,
        )
        assert out == pytest.approx(7.5, abs=1e-9)

    def test_saturates_at_fpaa_max_for_huge_positive_error(self):
        cfg = self._base_config()
        # PV way below setpoint → positive error → controller wants to push high.
        out = compute_fpaa(
            t_now=50.0, h=0.2, fpaa_sbc=0.0, fpaa_prev=149.0,
            paa_pred_hist=_hist_at(0.0), paa_true_hist=_hist_at(0.0),
            config=cfg,
        )
        assert out == pytest.approx(150.0, abs=1e-9)

    def test_saturates_at_fpaa_min_for_huge_negative_error(self):
        cfg = self._base_config()
        # PV way above setpoint → negative error → controller wants to push low.
        out = compute_fpaa(
            t_now=50.0, h=0.2, fpaa_sbc=0.0, fpaa_prev=1.0,
            paa_pred_hist=_hist_at(10000.0), paa_true_hist=_hist_at(10000.0),
            config=cfg,
        )
        assert out == pytest.approx(0.0, abs=1e-9)

    def test_error_source_switching_changes_output(self):
        cfg_pred = self._base_config(error_source="predicted")
        cfg_true = self._base_config(error_source="true")
        pred_hist = _hist_at(1100.0)
        true_hist = _hist_at(1300.0)

        out_pred = compute_fpaa(
            t_now=50.0, h=0.2, fpaa_sbc=0.0, fpaa_prev=5.0,
            paa_pred_hist=pred_hist, paa_true_hist=true_hist, config=cfg_pred,
        )
        out_true = compute_fpaa(
            t_now=50.0, h=0.2, fpaa_sbc=0.0, fpaa_prev=5.0,
            paa_pred_hist=pred_hist, paa_true_hist=true_hist, config=cfg_true,
        )
        assert out_pred != out_true

    def test_d_delay_invariant_under_td_zero(self):
        # With td=0, D term is gated off, so d_delay_steps should not matter.
        cfg0 = self._base_config(d_delay_steps=0, td=0.0)
        cfg1 = self._base_config(d_delay_steps=1, td=0.0)
        # Non-arithmetic history: second differences differ at d=0 vs d=1 windows,
        # so any D leakage would be exposed here.
        pred_hist = (1100.0, 1160.0, 1200.0, 1250.0)
        out0 = compute_fpaa(
            t_now=50.0, h=0.2, fpaa_sbc=0.0, fpaa_prev=5.0,
            paa_pred_hist=pred_hist, paa_true_hist=pred_hist, config=cfg0,
        )
        out1 = compute_fpaa(
            t_now=50.0, h=0.2, fpaa_sbc=0.0, fpaa_prev=5.0,
            paa_pred_hist=pred_hist, paa_true_hist=pred_hist, config=cfg1,
        )
        # compute_fpaa returns a 0-d JAX array. Handing one to
        # pytest.approx makes it take the ndarray path, which reaches for
        # arr.flat, a property JAX does not implement. Compare as floats,
        # as test_holdoff_returns_sbc below already does.
        assert float(out0) == pytest.approx(float(out1), rel=1e-12)

    def test_d_delay_changes_output_when_td_positive(self):
        cfg0 = self._base_config(d_delay_steps=0, td=0.1)
        cfg1 = self._base_config(d_delay_steps=1, td=0.1)
        # Non-arithmetic so the second differences differ at d=0 vs d=1 windows.
        pred_hist = (1100.0, 1160.0, 1200.0, 1250.0)
        out0 = compute_fpaa(
            t_now=50.0, h=0.2, fpaa_sbc=0.0, fpaa_prev=5.0,
            paa_pred_hist=pred_hist, paa_true_hist=pred_hist, config=cfg0,
        )
        out1 = compute_fpaa(
            t_now=50.0, h=0.2, fpaa_sbc=0.0, fpaa_prev=5.0,
            paa_pred_hist=pred_hist, paa_true_hist=pred_hist, config=cfg1,
        )
        assert out0 != out1

    def test_returns_jax_scalar_and_jit_traces(self):
        """Output is a 0-d jnp array and the function traces under jit."""
        cfg = self._base_config()
        out = compute_fpaa(
            t_now=50.0, h=0.2, fpaa_sbc=0.0, fpaa_prev=5.0,
            paa_pred_hist=_hist_at(1100.0), paa_true_hist=_hist_at(1100.0),
            config=cfg,
        )
        import jax.numpy as jnp
        assert isinstance(out, jax.Array)
        assert out.shape == ()
        assert jnp.issubdtype(out.dtype, jnp.floating)

        # JIT trace check: holdoff gate must use jnp.where, not Python `if`,
        # and there must be no float() conversion that would force a host copy.
        @jax.jit
        def jitted(t_now, fpaa_sbc, fpaa_prev, pred_hist, true_hist):
            return compute_fpaa(
                t_now=t_now, h=0.2, fpaa_sbc=fpaa_sbc, fpaa_prev=fpaa_prev,
                paa_pred_hist=pred_hist, paa_true_hist=true_hist, config=cfg,
            )

        # Evaluate both holdoff paths under jit.
        out_pre = jitted(jnp.asarray(5.0), jnp.asarray(0.0), jnp.asarray(5.0),
                         _hist_at(1100.0), _hist_at(1100.0))
        out_post = jitted(jnp.asarray(50.0), jnp.asarray(0.0), jnp.asarray(5.0),
                          _hist_at(1100.0), _hist_at(1100.0))
        assert isinstance(out_pre, jax.Array)
        assert isinstance(out_post, jax.Array)
        # Pre-holdoff: matches fpaa_sbc.
        assert float(out_pre) == pytest.approx(0.0, abs=1e-9)
