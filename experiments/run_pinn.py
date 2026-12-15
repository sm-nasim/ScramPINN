"""Train a PINN on one data-set case and compare with the CFD solution.

Forward (flight condition known, physics only):
    python experiments/run_pinn.py --case 0 --mode forward --plain     # plain PINN
    python experiments/run_pinn.py --case 0 --mode forward              # weighted + adaptive sampling
Inverse (flight condition unknown, 15 noisy wall taps):
    python experiments/run_pinn.py --case 0 --mode inverse --seeds 0 1 2 3
"""
import argparse
import json
import os
import sys
import time
from dataclasses import replace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import scrampinn  # noqa: F401,E402
import jax  # noqa: E402

jax.config.update("jax_default_matmul_precision", "highest")
import numpy as np  # noqa: E402

from scrampinn.geometry import Inlet  # noqa: E402
from scrampinn.pinn import GAMMA, Config, Problem, predict, train  # noqa: E402

TAPS_FLOOR = [0.10, 0.18, 0.26, 0.34, 0.45, 0.60, 0.75, 0.90, 1.05]
TAPS_CEIL = [0.15, 0.35, 0.55, 0.70, 0.85, 1.00]


def wall_taps(d, k, noise, rng):
    """Wall pressures p/p_inf from CFD case k at the tap locations (+ noise)."""
    M = d["params"][k, 0]
    p = d["fields"][k, 3] * GAMMA * M**2          # p / p_inf
    xc = d["xc"][:, 0]
    xs = np.array(TAPS_FLOOR + TAPS_CEIL)
    wall = np.array([0] * len(TAPS_FLOOR) + [1] * len(TAPS_CEIL))
    vals = np.array([np.interp(x, xc, p[:, 0] if w == 0 else p[:, -1]) for x, w in zip(xs, wall)])
    if noise > 0:
        vals = vals * (1 + noise * rng.standard_normal(len(vals)))
    return xs, wall, vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="results/dataset.npz")
    ap.add_argument("--case", type=int, default=0)
    ap.add_argument("--mode", choices=["forward", "inverse", "assim"], default="forward")
    ap.add_argument("--plain", action="store_true", help="no residual weighting, no adaptive sampling")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--noise", type=float, default=0.02)
    ap.add_argument("--eps", type=float, default=0.3)
    ap.add_argument("--integral", action="store_true", help="add the control-volume conservation loss")
    ap.add_argument("--w-int", type=float, default=1.0)
    ap.add_argument("--fixes", action="store_true",
                    help="inverse fixes: integral loss + noise-aware data term + perturbed observations")
    ap.add_argument("--extra-floor", type=float, nargs="*", default=[],
                    help="extra floor tap positions (m), PINN data only; the regressor keeps the 15 taps")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()

    TAPS_FLOOR.extend(a.extra_floor)
    d = np.load(a.data)
    M, al = (float(v) for v in d["params"][a.case])
    inlet = Inlet()
    cfg = Config(steps=a.steps, weighted=not a.plain, rad=not a.plain, eps=a.eps,
                 integral=a.integral or a.fixes, w_int=a.w_int,
                 sigma=a.noise if a.fixes else 0.0, perturb=a.fixes, w_data=100.0 if a.fixes else 10.0)
    if a.mode == "forward":
        prob = Problem(inlet, M=M, alpha=al)
    elif a.mode == "assim":
        # two-stage: flight condition from the CFD-trained regressor, field from the PINN + taps
        b = json.load(open("results/pinn/baseline_regression.json"))[str(a.case)]
        Mb, ab = float(np.mean(b["M"])), float(np.mean(b["alpha"]))
        xs, wall, vals = wall_taps(d, a.case, a.noise, np.random.default_rng(a.case))
        prob = Problem(inlet, M=Mb, alpha=ab, taps_x=xs, taps_wall=wall, taps_p=vals)
        print(f"assim: regressor gives M {Mb:.3f} alpha {ab:+.2f} (true {M:.3f} {al:+.2f})")
    else:
        xs, wall, vals = wall_taps(d, a.case, a.noise, np.random.default_rng(a.case))
        prob = Problem(inlet, taps_x=xs, taps_wall=wall, taps_p=vals)
    t0 = time.time()
    params, net, hist = train(prob, cfg, seeds=tuple(a.seeds))
    wall_t = time.time() - t0

    xc, yc, F = d["xc"], d["yc"], d["fields"][a.case]
    mean, std = predict(params, net, xc.ravel(), yc.ravel())
    mean, std = mean.reshape(4, *xc.shape), std.reshape(4, *xc.shape)
    rel = {n: float(np.linalg.norm(mean[i] - F[i]) / np.linalg.norm(F[i])) for i, n in enumerate("rho u v p".split())}
    rel["v"] = float(np.linalg.norm(mean[2] - F[2]) / np.linalg.norm(F[1]))   # v relative to |u| scale
    res = dict(case=a.case, M=M, alpha=al, mode=a.mode, plain=a.plain, seeds=a.seeds, steps=a.steps,
               wall_s=wall_t, rel_L2=rel, hist=hist)
    if a.mode == "inverse":
        res["M_pred"] = hist[-1]["M"]; res["alpha_pred"] = hist[-1]["alpha"]
    tag = a.tag or f"{a.mode}{'_plain' if a.plain else ''}{'_int' if a.integral and not a.fixes else ''}" \
        f"{'_fix' if a.fixes else ''}_c{a.case}"
    os.makedirs("results/pinn", exist_ok=True)
    np.savez_compressed(f"results/pinn/{tag}.npz", mean=mean, std=std, cfd=F, xc=xc, yc=yc,
                        xv=d["xv"], yv=d["yv"], M=M, alpha=al)
    json.dump(res, open(f"results/pinn/{tag}.json", "w"), indent=1)
    print(f"[{tag}] {wall_t:.0f}s  rel L2: " + "  ".join(f"{k} {v:.3f}" for k, v in rel.items()))
    if a.mode == "inverse":
        print(f"  M true {M:.3f}  pred {np.mean(res['M_pred']):.3f} ± {np.std(res['M_pred']):.3f}   "
              f"alpha true {al:+.2f}  pred {np.mean(res['alpha_pred']):+.2f} ± {np.std(res['alpha_pred']):.2f}")


if __name__ == "__main__":
    main()
