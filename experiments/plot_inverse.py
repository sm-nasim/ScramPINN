"""Inverse-problem summary figure.

(a, b) flight condition inferred from wall taps: CFD-trained regressor vs single-stage inverse PINN.
(c, d) wall pressure on the floor and ceiling for the design case: CFD, forward PINN (no data),
       two-stage PINN (regressor condition + tap assimilation).

    python experiments/plot_inverse.py
"""
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from scrampinn import plotting as P  # noqa: E402
from run_pinn import TAPS_FLOOR, TAPS_CEIL, wall_taps  # noqa: E402

G = 1.4
CASES = [0, 74, 81, 110, 70, 107]
R = "results/pinn"


def main():
    P.apply()
    base = json.load(open(f"{R}/baseline_regression.json"))
    inv = json.load(open(f"{R}/inverse_fix_c0.json"))

    fig, ax = plt.subplots(2, 2, figsize=(6.6, 5.0))
    for j, (key, tkey, lab, lim) in enumerate([("M", "M_true", r"$M_\infty$", (4.0, 7.0)),
                                              ("alpha", "a_true", r"$\alpha$ (deg)", (-2.0, 2.0))]):
        a = ax[0, j]
        a.plot(lim, lim, color="0.6", lw=0.7, zorder=0)
        t = np.array([base[str(c)][tkey] for c in CASES])
        m = np.array([np.mean(base[str(c)][key]) for c in CASES])
        s = np.array([np.std(base[str(c)][key]) for c in CASES])
        a.errorbar(t, m, yerr=s, fmt="o", ms=4, mfc="white", mec="black", ecolor="black",
                   lw=0.8, label="CFD-trained regressor")
        ip = np.array(inv[f"{key}_pred"])
        a.errorbar([base["0"][tkey]], [ip.mean()], yerr=[ip.std()], fmt="s", ms=4.5,
                   color=P.OURS["color"], lw=0.8, label="inverse PINN (design case)")
        a.set_xlim(lim); a.set_ylim(lim)
        a.set_xlabel(f"true {lab}"); a.set_ylabel(f"inferred {lab}")
        P.panel(a, f"({'ab'[j]})")
    ax[0, 0].legend(loc="upper left", bbox_to_anchor=(0.0, 0.89), handlelength=1.5)

    d = np.load("results/dataset.npz")
    fw = np.load(f"{R}/forward_int_c0.npz")
    asm = np.load(f"{R}/assim_fix_c0.npz")
    Mb = float(np.mean(base["0"]["M"]))
    xc = fw["xc"][:, 0]
    xs, wall, vals = wall_taps(d, 0, 0.02, np.random.default_rng(0))
    for j, (w, name) in enumerate([(0, "floor"), (-1, "ceiling")]):
        a = ax[1, j]
        a.plot(xc, fw["cfd"][3][:, w] * G * 25, **P.REF, label="CFD (Euler)")
        a.plot(xc, fw["mean"][3][:, w] * G * 25, **P.OTHER, label="forward PINN, no data")
        a.plot(xc, asm["mean"][3][:, w] * G * Mb**2, **P.OURS, label="two-stage PINN + taps")
        k = wall == (0 if w == 0 else 1)
        a.plot(xs[k], vals[k], "v", ms=4.5, mfc="white", mec="black", mew=0.8, label="wall taps (2% noise)")
        a.set_xlim(0, 1.2); a.set_xlabel(r"$x$ (m)"); a.set_ylabel(rf"$p/p_\infty$, {name}")
        P.panel(a, f"({'cd'[j]})")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    h, l = ax[1, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0), fontsize=8)
    os.makedirs("figures", exist_ok=True)
    fig.savefig("figures/inverse_summary.png")
    fig.savefig("figures/inverse_summary.pdf")
    print("wrote figures/inverse_summary.png")


if __name__ == "__main__":
    main()
