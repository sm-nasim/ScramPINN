"""Reference CFD data set of started inlet flows for the PINN.

Latin-hypercube samples of flight Mach number and flow angle; each case is a
steady 2-D Euler solution. Saved in non-dimensional form (density / rho_inf,
velocity / U_inf, pressure / (rho_inf U_inf^2)) together with the wall pressures.

    python experiments/make_dataset.py --n 120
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


def lhs(n, lo, hi, rng):
    d = len(lo)
    u = (np.argsort(rng.random((d, n)), 1).T + rng.random((n, d))) / n
    return np.asarray(lo) + u * (np.asarray(hi) - np.asarray(lo))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--M", type=float, nargs=2, default=[4.0, 7.0])
    ap.add_argument("--alpha", type=float, nargs=2, default=[-2.0, 4.0])
    ap.add_argument("--Nx", type=int, default=400)
    ap.add_argument("--Ny", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/dataset.npz")
    a = ap.parse_args()

    inlet = Inlet()
    g = make_grid(inlet, a.Nx, a.Ny)
    P = lhs(a.n, [a.M[0], a.alpha[0]], [a.M[1], a.alpha[1]], np.random.default_rng(a.seed))
    P = np.vstack([[5.0, 0.0], P])          # case 0: the design point
    out, keep, t0 = [], [], time.time()
    for k, (M, al) in enumerate(P):
        fs = Freestream(M=float(M), alpha=float(al))
        U, hist = solve(g, fs, max_iter=40000, verbose=False)
        f = fields(U)
        ok = bool(np.isfinite(f["p"]).all() and f["M"].min() > 1.0)   # started: supersonic everywhere
        U_inf = fs.speed
        out.append(np.stack([f["rho"] / fs.rho, f["u"] / U_inf, f["v"] / U_inf,
                             f["p"] / (fs.rho * U_inf**2)]).astype(np.float32))
        keep.append(ok)
        if k % 10 == 0:
            print(f"case {k:3d}  M {M:.2f}  alpha {al:+.2f}  iters {hist[-1][0]}  "
                  f"min Mach {f['M'].min():.2f}  {'ok' if ok else 'NOT STARTED'}  ({time.time()-t0:.0f}s)", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, params=P, started=np.array(keep), fields=np.array(out),
                        xc=g.xc, yc=g.yc, xv=g.xv, yv=g.yv, area=g.area)
    print(f"saved {a.out}: {len(P)} cases, {int(np.sum(keep))} started")


if __name__ == "__main__":
    main()
