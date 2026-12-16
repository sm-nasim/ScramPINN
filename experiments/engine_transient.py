"""Time-accurate scramjet operation: start-up, fuel on, over-fuelling and unstart.

Fuel schedule (equivalence ratio phi):
    0 to 3 ms        cold flow: the inlet starts, shock system forms
    3 to 5 ms        fuel ramps to phi = 0.25: supersonic combustion, thrust
    5 to 10 ms       steady scram-mode operation
    10 to 16 ms      fuel ramps to phi = 0.8: heat release chokes the combustor, a shock train
                     moves up the isolator, the engine unstarts and the flow spills
    16 to 26 ms      unstarted

Saves frames (pressure, temperature, fuel, Mach) and time histories (thrust, phi,
specific impulse, position of the most upstream subsonic flow) to results/engine_M5.npz.

    python experiments/engine_transient.py
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import scrampinn  # noqa: F401,E402
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from scrampinn.engine import Engine, F_ST, G0, engine_fields, make_engine_solver  # noqa: E402
from scrampinn.euler import Freestream  # noqa: E402
from scrampinn.geometry import make_grid  # noqa: E402

SNAPS = (9.0, 15.0, 25.0)      # full-resolution snapshots (ms): scram mode, dual mode, unstarted
SCHEDULE = [(0.0, 0.0), (3.0, 0.0), (5.0, 0.25), (10.0, 0.25), (16.0, 0.8), (26.0, 0.8)]   # (ms, phi)


def phi_at(t_ms):
    ts, ps = zip(*SCHEDULE)
    return float(np.interp(t_ms, ts, ps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Nx", type=int, default=860)
    ap.add_argument("--Ny", type=int, default=120)
    ap.add_argument("--frame-ms", type=float, default=0.1)
    ap.add_argument("--out", default="results/engine_M5.npz")
    a = ap.parse_args()

    eng, fs = Engine(), Freestream()
    g = make_grid(eng, a.Nx, a.Ny)
    adv, thrust, init, mdot = make_engine_solver(eng, g, fs)
    U, t = init(), jnp.array(0.0)
    xc = g.xc[:, 0]
    t_end = SCHEDULE[-1][0]
    frames, T_hist, F_hist, P_hist, X_hist, snaps = [], [], [], [], [], {}
    steps, t0 = 400, time.time()
    while float(t) * 1e3 < t_end:
        t_ms = float(t) * 1e3
        phi = phi_at(t_ms)
        target = t_ms + a.frame_ms
        while float(t) * 1e3 < target:
            U, t = adv(U, steps, phi, t)
        f = engine_fields(U)
        if not np.all(np.isfinite(f["p"])):
            raise FloatingPointError(f"diverged at t = {float(t)*1e3:.2f} ms")
        Mm = f["M"].mean(1)
        sub = np.where((Mm < 1.0) & (xc > eng.x_le))[0]
        xs = xc[sub[0]] if len(sub) else np.nan
        Fx = float(thrust(U))
        frames.append(np.stack([f["p"], f["T"], f["Y"], f["M"]])[:, ::2].astype(np.float32))
        T_hist.append(float(t) * 1e3); F_hist.append(Fx); P_hist.append(phi); X_hist.append(xs)
        for ts in SNAPS:
            if ts not in snaps and T_hist[-1] >= ts:
                snaps[ts] = np.stack([f[q] for q in ("rho", "u", "v", "p", "T", "Y")]).astype(np.float32)
        k = len(T_hist)
        if k % 10 == 0:
            isp = Fx / (phi * F_ST * mdot * G0) if phi > 0 else float("nan")
            print(f"t {T_hist[-1]:6.2f} ms  phi {phi:.2f}  thrust {Fx/1e3:6.2f} kN/m  Isp {isp:6.0f} s  "
                  f"subsonic from x = {xs:.3f}  ({time.time()-t0:.0f} s)", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, frames=np.array(frames), t=np.array(T_hist), thrust=np.array(F_hist),
                        phi=np.array(P_hist), x_sub=np.array(X_hist), xv=g.xv[::2], yv=g.yv[::2],
                        xc=g.xc[::2], p_inf=fs.p,
                        snap_t=np.array(sorted(snaps)), snaps=np.array([snaps[k] for k in sorted(snaps)]),
                        xv_full=g.xv, yv_full=g.yv, xc_full=g.xc, yc_full=g.yc, u_inf=fs.u, T_inf=fs.T, M_inf=fs.M, mdot_air=mdot, F_ST=F_ST)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
