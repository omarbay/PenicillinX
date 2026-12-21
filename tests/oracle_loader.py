"""Load a MATLAB oracle `.mat` case into the port's own input objects.

`tests/oracle_data.mat` and the files in `tests/oracle_cases/` all
share one layout: `x0`, `par`, `Ctrl_flags`, `Xd` (disturbances) and `X` (the
reference trajectory). test_oracle.py unpacked that inline; this module is the
same code, reusable, so the per-fault and per-inhibition cases can be compared
too instead of sitting on disk unused.
"""

from pathlib import Path

import jax.numpy as jnp
import scipy.io as sio

from penicillin_gym.sim.core.types import ControlFlags, InitialConditions
from penicillin_gym.sim.core.parameters import ModelParameters
from penicillin_gym.sim.disturbances.generator import DisturbanceArrays

#: Per-case MATLAB references, kept in-tree so the parity tests run from a
#: bare clone, the same way tests/oracle_data.mat already is.
#: scripts/matlab_oracle_cases.m regenerates them; copy its output here.
#: The IndPenSim source tree is used as a fallback when this package is
#: checked out next to it.
ORACLE_CASES_DIR = Path(__file__).resolve().parent / "oracle_cases"
if not ORACLE_CASES_DIR.is_dir():
    ORACLE_CASES_DIR = (
        Path(__file__).resolve().parents[2] / "IndPenSim_V2.01" / "oracle_cases"
    )

_X0_FIELDS = (
    "S", "DO2", "O2", "X", "P", "V", "Wt", "pH", "T", "CO2outgas",
    "a0", "a1", "a3", "a4", "Culture_age", "PAA", "NH3", "mux", "mup",
)

_DIST_FIELDS = (
    "distMuP", "distMuX", "distcs", "distcoil",
    "distabc", "distPAA", "distTcin", "distO_2in",
)


def load_case(path):
    """Return `(x0, params, ctrl_flags, disturbances, X_ref)` from a .mat file."""
    mat = sio.loadmat(str(path), simplify_cells=True)

    x0 = InitialConditions(**{f: float(mat["x0"][f]) for f in _X0_FIELDS})

    # par(42) = g (gravity) is a module constant here, so drop it and keep the
    # remaining indices aligned with ModelParameters' field order.
    par = list(mat["par"])
    par = par[:41] + par[42:]
    fields = list(ModelParameters.__dataclass_fields__.keys())
    params = ModelParameters(**{f: float(par[i]) for i, f in enumerate(fields)})

    c = mat["Ctrl_flags"]
    ctrl_flags = ControlFlags(
        SBC=int(c["SBC"]),
        PRBS=int(c["PRBS"]),
        Fixed_Batch_length=int(c["Fixed_Batch_length"]),
        IC=int(c["IC"]),
        Inhib=int(c["Inhib"]),
        Dis=int(c["Dis"]),
        Faults=int(c["Faults"]),
        Vis=int(c["Vis"]),
        Raman_spec=int(c["Raman_spec"]),
        T_sp=float(c["T_sp"]),
        pH_sp=float(c["pH_sp"]),
        Off_line_m=12,
        Off_line_delay=4,
        Batch_Num=int(c["Batch_Num"]),
    )

    dist = DisturbanceArrays(
        **{f: jnp.array(mat["Xd"][f]["y"]) for f in _DIST_FIELDS}
    )

    return x0, params, ctrl_flags, dist, mat["X"]
