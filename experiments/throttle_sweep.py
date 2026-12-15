"""Throttle sweep: close the exit throttle step by step until the inlet unstarts.

Each case starts from the previous steady solution (continuation), the way a
throttling experiment is run. For every throttle setting the full steady field
is saved; this is the reference data set for the PINN.

    python experiments/throttle_sweep.py --M 5 --tau 0 0.3 0.4 0.45 0.5
"""
from dataclasses import replace
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import scrampinn  # noqa: F401,E402
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import numpy as np  # noqa: E402

from scrampinn.euler import Freestream, fields, solve  # noqa: E402
from scrampinn.geometry import Inlet, make_grid  # noqa: E402


def shock_x(g, f, x_max=np.inf):
    """Most upstream x (before x_max) where the duct-averaged Mach number drops below 1."""
    Mbar = (f["M"] * g.dy).sum(1) / g.dy.sum(1)
    sub = np.where((Mbar < 1.0) & (g.xc[:, 0] < x_max))[0]
    return float(g.xc[sub[0], 0]) if len(sub) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=float, default=5.0)
    ap.add_argument("--tau", type=float, nargs="+", default=[0.0, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6],
                    help="throttle blockage (fraction of duct height)")
    ap.add_argument("--Nx", type=int, default=400)
    ap.add_argument("--Ny", type=int, default=100)
    ap.add_argument("--out", default="results/sweep_M5.npz")
    a = ap.parse_args()

    fs = Freestream(M=a.M)
    U, rows, F = None, [], []
    for tau in a.tau:
        t0 = time.time()
        inlet = replace(Inlet(), tau=tau)
        g = make_grid(inlet, a.Nx, a.Ny)
        U, hist = solve(g, fs, U0=U, max_iter=120000, verbose=False)
        f = fields(U)
        xs = shock_x(g, f, inlet.x_t0)
        unstart = bool(np.isfinite(xs) and xs < inlet.x_shoulder)
        rows.append((tau, xs, hist[-1][0], hist[-1][1], unstart))
        F.append(np.stack([f[k] for k in ("rho", "u", "v", "p")]))
        pis = (f["p"] * g.dy).sum(1) / g.dy.sum(1)
        i_t = np.argmin(np.abs(g.xc[:, 0] - inlet.x_t0))
        print(f"tau {tau:5.3f}: shock x = {xs:.3f} m  p(isolator exit)/p_inf {pis[i_t]/fs.p:6.1f}  "
              f"iters {hist[-1][0]:6d}  change {hist[-1][1]:.1e}  {'UNSTART' if unstart else ''}  "
              f"({time.time()-t0:.0f}s)", flush=True)
        if unstart:
            break
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, xc=g.xc, yc=g.yc, xv=g.xv, yv=g.yv, area=g.area, M_inf=a.M,
                        p_inf=fs.p, T_inf=fs.T, tau=np.array([r[0] for r in rows]),
                        shock_x=np.array([r[1] for r in rows]), unstart=np.array([r[4] for r in rows]),
                        fields=np.array(F))
    print("saved", a.out)


if __name__ == "__main__":
    main()
