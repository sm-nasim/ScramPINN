"""Compare PINN solutions with CFD: pressure fields and wall-pressure profiles.

    python experiments/plot_pinn.py --runs forward_plain_c0 forward_c0 --labels "plain PINN" "weighted + adaptive PINN"
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scrampinn import plotting as pl  # noqa: E402

GAMMA = 1.4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--out", default="figures/pinn_forward.png")
    a = ap.parse_args()
    pl.apply()
    R = [np.load(f"results/pinn/{r}.npz") for r in a.runs]
    d0 = R[0]
    M = float(d0["M"])
    to_ratio = GAMMA * M**2                      # p_hat -> p / p_inf
    xv, yv, xc = d0["xv"], d0["yv"], d0["xc"][:, 0]
    n = 1 + len(R)
    fig = plt.figure(figsize=(6.8, 1.25 * n + 2.3))
    gs = fig.add_gridspec(n + 1, 1, height_ratios=[1] * n + [1.7], hspace=0.18)
    fields = [("CFD (reference)", d0["cfd"][3])] + [(l, r["mean"][3]) for l, r in zip(a.labels, R)]
    letters = iter("abcdefgh")
    for k, (lab, p) in enumerate(fields):
        ax = fig.add_subplot(gs[k])
        m = ax.pcolormesh(xv, yv, np.log10(np.clip(p * to_ratio, 1e-3, None)), cmap="magma_r",
                          vmin=0, vmax=1.2, shading="flat", rasterized=True)
        ax.set_aspect("equal"); ax.set_xlim(0, xv.max()); ax.set_ylim(0, 0.2)
        ax.tick_params(labelbottom=False); ax.set_ylabel(r"$y$ (m)")
        ax.text(0.995, 1.04, lab, transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5)
        pl.panel(ax, f"({next(letters)})", 0.0, 1.17)
    cax = fig.add_axes([0.915, 0.47, 0.014, 0.4])
    cb = fig.colorbar(m, cax=cax); cb.set_label(r"$\log_{10}(p/p_\infty)$")
    ax = fig.add_subplot(gs[n])
    ax.plot(xc, d0["cfd"][3][:, 0] * to_ratio, label="CFD, floor", **pl.REF)
    ax.plot(xc, d0["cfd"][3][:, -1] * to_ratio, color="black", lw=0.8, ls=":", label="CFD, ceiling")
    styles = [pl.OTHER, pl.OURS]
    for r, lab, st in zip(R, a.labels, styles[-len(R):]):
        ax.plot(xc, r["mean"][3][:, 0] * to_ratio, label=f"{lab}, floor", **st)
    ax.set_xlim(0, xv.max()); ax.set_xlabel(r"$x$ (m)"); ax.set_ylabel(r"wall $p/p_\infty$")
    ax.legend(loc="upper left", bbox_to_anchor=(0.06, 1.0), ncol=1, fontsize=7.5)
    pl.panel(ax, f"({next(letters)})", 0.0, 1.12)
    fig.savefig(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
