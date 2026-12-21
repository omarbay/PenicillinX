import jax
import jax.numpy as jnp
from penicillin_gym.sim.step import (
    PIDLoopGains, PIDGains, FaultOverrides, Disturbances,
    PAAPIConfig, StepInputs, StepperState,
)

def _make_pid_gains():
    g = PIDLoopGains(Kp=jnp.float32(1), Ti=jnp.float32(2), Td=jnp.float32(3))
    return PIDGains(pH_base=g, pH_acid=g, T_cool=g, T_heat=g)

def test_pid_gains_pytree_roundtrip():
    g = _make_pid_gains()
    leaves, treedef = jax.tree_util.tree_flatten(g)
    g2 = jax.tree_util.tree_unflatten(treedef, leaves)
    assert jax.tree_util.tree_all(jax.tree_util.tree_map(jnp.array_equal, g, g2))

def test_step_inputs_pytree_roundtrip():
    z = jnp.float32(0.0)
    fo = FaultOverrides(
        Fg=z, Fg_mask=jnp.bool_(False),
        pressure=z, pressure_mask=jnp.bool_(False),
        Fs=z, Fs_mask=jnp.bool_(False),
        Fb=z, Fb_mask=jnp.bool_(False),
        Fc=z, Fc_mask=jnp.bool_(False),
        T_error=z, T_error_mask=jnp.bool_(False),
        pH_error=z, pH_error_mask=jnp.bool_(False),
        fault_ref=z,
    )
    d = Disturbances(distMuP=z, distMuX=z, distcs=z, distcoil=z,
                     distabc=z, distPAA=z, distTcin=z, distO_2in=z)
    paa = PAAPIConfig(setpoint=z, kp=z, ti=z, td=z, holdoff_h=z,
                      error_source=jnp.int32(0), d_source=jnp.int32(0),
                      d_delay_steps=jnp.int32(0))
    si = StepInputs(
        Fs=z, Fg=z, Foil=z, Fpaa_sbc=z, Fw=z, pressure=z, Fremoved=z,
        pH_sp=z, T_sp=z, pid_gains=_make_pid_gains(), paa_pi=paa,
        faults=fo, disturbances=d, t_start=z, t_end=z,
    )
    leaves, treedef = jax.tree_util.tree_flatten(si)
    si2 = jax.tree_util.tree_unflatten(treedef, leaves)
    assert jax.tree_util.tree_all(jax.tree_util.tree_map(jnp.array_equal, si, si2))

from penicillin_gym.sim.step import (
    no_faults, zero_disturbances, default_paa_pi_config,
)

def test_no_faults_all_masks_false():
    f = no_faults()
    for mask in (f.Fg_mask, f.pressure_mask, f.Fs_mask, f.Fb_mask,
                 f.Fc_mask, f.T_error_mask, f.pH_error_mask):
        assert mask.dtype == jnp.bool_
        assert mask == jnp.bool_(False)
    assert f.fault_ref == jnp.float32(0.0)

def test_zero_disturbances_all_zero():
    d = zero_disturbances()
    for v in d:
        assert v == jnp.float32(0.0)

def test_default_paa_pi_holdoff_matches_paper():
    cfg = default_paa_pi_config()
    # PAA_PI_HOLDOFF_H = 25.0 in constants.py (paper-faithful value)
    assert float(cfg.holdoff_h) == 25.0
