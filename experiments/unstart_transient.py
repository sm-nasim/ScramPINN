"""Time-accurate throttle-induced unstart.

Start from the steady started flow with a slightly closed throttle, then close
it to tau_end at t = 0 and march in time (the SSP-RK2 scheme with a global CFL
step is time accurate). The choked throttle launches a normal shock that runs
upstream through the isolator and is expelled through the inlet: unstart.
Frames of the full field and the wall pressures are saved for the animation and
as space-time data for the inverse problem.

    python experiments/unstart_transient.py --tau-end 0.4
"""
import argparse
import os
import sys
import time
from dataclasses import replace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import scrampinn  # noqa: F401,E402
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from scrampinn.euler import Freestream, cons2prim, fields, make_solver, solve, GAMMA  # noqa: E402
from scrampinn.geometry import Inlet, make_grid  # noqa: E402
from throttle_sweep import shock_x  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=float, default=5.0)
    ap.add_argument("--tau0", type=float, default=0.2)
    ap.add_argument("--tau-end", type=float, default=0.4)
    ap.add_argument("--Nx", type=int, default=480)
    ap.add_argument("--Ny", type=int, default=100)
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--every", type=int, default=500, help="iterations between frames")
    ap.add_argument("--out", default="results/unstart_M5.npz")
    a = ap.parse_args()

    fs = Freestream(M=a.M)
    g0 = make_grid(replace(Inlet(), tau=a.tau0), a.Nx, a.Ny)
    U, _ = solve(g0, fs, verbose=False)
    inlet = replace(Inlet(), tau=a.tau_end)
    g = make_grid(inlet, a.Nx, a.Ny)
    advance, _ = make_solver(g, fs)

    # physical time per iteration: re-evaluate the CFL step from the state
    def dt_of(U):
        r, u, v, p = cons2prim(U)
        c = jnp.sqrt(GAMMA * p / r)
        return float(0.45 / jnp.max((jnp.abs(u) + c) / g.dx + (jnp.abs(v) + c) / jnp.asarray(g.dy)))

    t, frames, times, xs = 0.0, [], [], []
    t0 = time.time()
    for k in range(a.frames):
        f = fields(U)
        frames.append(np.stack([f[q] for q in ("rho", "u", "v", "p")]).astype(np.float32))
        times.append(t); xs.append(shock_x(g, f, inlet.x_t0))
        if k % 10 == 0:
            print(f"frame {k:3d}  t = {t*1e3:6.3f} ms  shock x = {xs[-1]:.3f} m", flush=True)
        dt = dt_of(U)
        U, _ = advance(U, a.every)
        t += dt * a.every   # dt changes slowly; this is accurate to a few percent
    print(f"done in {time.time()-t0:.0f}s")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, xc=g.xc, yc=g.yc, xv=g.xv, yv=g.yv, t=np.array(times), shock_x=np.array(xs),
                        frames=np.array(frames), M_inf=a.M, p_inf=fs.p, tau0=a.tau0, tau_end=a.tau_end)
    print("saved", a.out)


if __name__ == "__main__":
    main()
