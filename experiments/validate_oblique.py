"""Validate the Euler solver against oblique-shock theory on the inlet ramp.

The ramp shock starts at the ramp corner; upstream of where the reflected shock
returns to the floor, the ramp pressure must equal the theta-beta-M value, and
the shock must leave the corner at the theoretical angle beta.

    python experiments/validate_oblique.py --Nx 400 --Ny 100
"""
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
from scrampinn.theory import oblique_jump  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Nx", type=int, default=400)
    ap.add_argument("--Ny", type=int, default=100)
    ap.add_argument("--M", type=float, default=5.0)
    ap.add_argument("--out", default="results/validate_oblique.npz")
    a = ap.parse_args()

    inlet, fs = Inlet(), Freestream(M=a.M)
    g = make_grid(inlet, a.Nx, a.Ny)
    t0 = time.time()
    U, hist = solve(g, fs)
    wall = time.time() - t0
    f = fields(U)

    beta, p21, *_ = oblique_jump(fs.M, inlet.ramp_deg)
    xr = g.xc[:, 0]
    seg = (xr > inlet.x_ramp + 0.08) & (xr < inlet.x_shoulder - 0.03)
    p_ramp = f["p"][seg, 0].mean() / fs.p
    # shock angle: along each column on the ramp, the first cell (from the top) whose
    # pressure exceeds the mid-point between p1 and p2 marks the shock
    xs, ys = [], []
    for i in np.where((xr > inlet.x_ramp + 0.03) & (xr < inlet.x_ramp + 0.25))[0]:
        col = f["p"][i] / fs.p
        j = np.where(col > 0.5 * (1 + p21))[0]
        if len(j):
            xs.append(g.xc[i, j.max()]); ys.append(g.yc[i, j.max()])
    slope = np.polyfit(xs, ys, 1)[0]
    beta_num = np.degrees(np.arctan(slope))
    print(f"wall time {wall:.1f}s, {hist[-1][0]} iterations, grid {a.Nx}x{a.Ny}")
    print(f"ramp p2/p1: solver {p_ramp:.4f}  theory {p21:.4f}  error {100*(p_ramp/p21-1):+.2f}%")
    print(f"shock angle: solver {beta_num:.2f} deg  theory {beta:.2f} deg")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, xc=g.xc, yc=g.yc, xv=g.xv, yv=g.yv, hist=np.array(hist), wall=wall,
                        p21_num=p_ramp, p21_th=p21, beta_num=beta_num, beta_th=beta, **f)


if __name__ == "__main__":
    main()
