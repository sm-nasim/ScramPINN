import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import scrampinn  # noqa: F401,E402
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

from scrampinn.euler import Freestream, fields, solve  # noqa: E402
from scrampinn.geometry import Inlet, make_grid  # noqa: E402
from scrampinn.theory import normal_jump, oblique_jump  # noqa: E402


def test_oblique_theory():
    beta, p21, *_ = oblique_jump(5.0, 10.0)
    assert abs(beta - 19.38) < 0.02 and abs(p21 - 3.044) < 0.005
    p, M2 = normal_jump(2.0)
    assert abs(p - 4.5) < 1e-12 and abs(M2 - 0.5774) < 1e-3


def test_grid_geometry():
    g = make_grid(Inlet(), 60, 20)
    assert np.all(g.area > 0)
    assert np.allclose(np.hypot(g.njx, g.njy), 1.0)
    # total cell area equals the duct area between the walls
    x = np.linspace(0, Inlet().L, 20001)
    duct = np.trapezoid(Inlet().y_up(x) - Inlet().y_low(x), x)
    assert abs(g.area.sum() / duct - 1) < 1e-3


def test_ramp_pressure_matches_theory():
    inlet, fs = Inlet(), Freestream()
    g = make_grid(inlet, 160, 40)
    U, _ = solve(g, fs, max_iter=20000, verbose=False)
    f = fields(U)
    xr = g.xc[:, 0]
    seg = (xr > inlet.x_ramp + 0.1) & (xr < inlet.x_shoulder - 0.03)
    p_num = f["p"][seg, 0].mean() / fs.p
    assert abs(p_num / oblique_jump(fs.M, inlet.ramp_deg)[1] - 1) < 0.02
    assert np.isfinite(f["p"]).all() and (f["p"] > 0).all()


def test_engine_runs_and_burns():
    """Short cold + fuelled run of the full engine on a coarse grid: finite, fuel burns, heat raises T."""
    import jax.numpy as jnp
    from scrampinn.engine import Engine, engine_fields, make_engine_solver
    eng = Engine()
    g = make_grid(eng, 172, 24)
    adv, thrust, init, _ = make_engine_solver(eng, g, Freestream())
    U, t = adv(init(), 600, 0.0, jnp.array(0.0))
    Tc = engine_fields(U)["T"].max()
    U, t = adv(U, 600, 0.25, t)
    f = engine_fields(U)
    assert np.all(np.isfinite(f["p"])) and f["T"].max() > Tc + 300
    assert np.isfinite(float(thrust(U)))
