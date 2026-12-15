"""Animation and snapshot figure of the scramjet transient (results/engine_M5.npz).

The engine is drawn as in the usual schematic: vehicle body on top, cowl underneath
(the solver's lower wall is the vehicle, so y is flipped for display).

    python experiments/animate_engine.py
"""
import io
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scrampinn import plotting as P  # noqa: E402
from scrampinn.engine import Engine  # noqa: E402

ENG = Engine()
TOP = 0.15                      # display height of the vehicle body


def mode(phi, xs):
    if np.isnan(xs):
        return "cold flow: inlet started" if phi == 0 else "scram mode: supersonic combustion"
    if xs > ENG.x_lip:
        return "dual mode: combustion pressure rise drives a shock upstream"
    return "unstart: shock expelled, air spills around the inlet"


def phases(t, phi, xs):
    names, gone = [], False
    for p, x in zip(phi, xs):
        gone = gone or (not np.isnan(x) and x <= ENG.x_lip)
        if gone:
            names.append("unstart")
        elif np.isnan(x):
            names.append("cold" if p == 0 else "scram mode")
        elif x > ENG.x_lip:
            names.append("dual mode")
        else:
            names.append("unstart")
    out, s = [], 0
    for i in range(1, len(names) + 1):
        if i == len(names) or names[i] != names[s]:
            out.append((t[s], t[i] if i < len(names) else t[-1], names[s])); s = i
    return out


def draw_engine(ax, labels=False):
    x = np.linspace(ENG.x_le, ENG.L, 400)
    yb = -ENG.y_low(x)
    ax.add_patch(Polygon(np.c_[np.r_[x, x[::-1]], np.r_[yb, np.full_like(x, TOP)]],
                         closed=True, fc="0.78", ec="black", lw=0.8, zorder=3))
    xc = np.array([ENG.x_lip, ENG.x_lip + 0.10, ENG.x_cte - 0.04, ENG.x_cte])
    yc = -ENG.H
    ax.add_patch(Polygon([[xc[0], yc], [xc[3], yc], [xc[2], yc - 0.018], [xc[1], yc - 0.018]],
                         closed=True, fc="0.78", ec="black", lw=0.8, zorder=3))
    if labels:
        kw = dict(fontsize=7.5, ha="center", va="center", zorder=4)
        ax.text(0.42, 0.085, "vehicle forebody (inlet ramps)", **kw)
        ax.text(0.95, 0.085, "isolator", **kw)
        ax.text(1.35, 0.085, "combustor", **kw)
        ax.text(1.85, 0.125, "nozzle", **kw)
        ax.text(ENG.x_cte + 0.03, -ENG.H - 0.012, "cowl", fontsize=7.5, ha="left", va="center", zorder=4)
        ax.annotate(r"H$_2$ injection", xy=(ENG.x_comb + 0.02, -ENG.y_low(ENG.x_comb) - 0.004),
                    xytext=(ENG.x_comb + 0.02, 0.03), fontsize=7.5, ha="center", zorder=5,
                    arrowprops=dict(arrowstyle="->", lw=0.7))


def field(ax, xv, yv, q, cmap, vmin, vmax):
    m = ax.pcolormesh(xv, -yv, q, cmap=cmap, vmin=vmin, vmax=vmax, shading="flat", rasterized=True)
    ax.set_xlim(0, ENG.L); ax.set_ylim(-0.27, TOP); ax.set_aspect("equal")
    ax.set_axis_off()
    return m


def cbar(fig, ax, m, label, ticks=None):
    cax = ax.inset_axes([1.01, 0.08, 0.012, 0.84])
    cb = fig.colorbar(m, cax=cax, ticks=ticks)
    cb.set_label(label, fontsize=8); cb.ax.tick_params(labelsize=7.5)


def frame(z, k, ph, Fk):
    xv, yv = z["xv"], z["yv"]
    p, T = z["frames"][k, 0] / float(z["p_inf"]), z["frames"][k, 1]
    t, F, phi, xs = z["t"], z["thrust"] / 1e3, z["phi"], z["x_sub"]
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 0.95], hspace=0.12, left=0.07, right=0.9, top=0.93, bottom=0.09)
    a = fig.add_subplot(gs[0]); b = fig.add_subplot(gs[1]); c = fig.add_subplot(gs[2])
    m = field(a, xv, yv, T, "YlOrRd", 200, 3200); draw_engine(a, labels=True)
    cbar(fig, a, m, "temperature (K)", [500, 1500, 2500])
    m = field(b, xv, yv, np.log10(p), "GnBu", 0, 2.2); draw_engine(b)
    cbar(fig, b, m, r"$\log_{10}(p/p_\infty)$", [0, 1, 2])
    P.panel(a, "(a)", -0.04, 1.0); P.panel(b, "(b)", -0.04, 1.0)
    fig.suptitle(rf"Mach 5 scramjet, $t$ = {t[k]:5.2f} ms, fuel $\phi$ = {phi[k]:.2f}:  {mode(phi[k], xs[k])}",
                 x=0.07, ha="left", fontsize=9)
    shade = {"cold": "0.97", "scram mode": "0.90", "dual mode": "0.97", "unstart": "0.90"}
    for t0, t1, name in ph:
        c.axvspan(t0, t1, color=shade[name], lw=0, zorder=0)
        c.text(0.5 * (t0 + t1), 7.0, name, ha="center", va="center", fontsize=7.5)
    c.axhline(0, color="0.5", lw=0.6)
    c.plot(t, F, color="0.75", lw=0.8)
    c.plot(t[: k + 1], F[: k + 1], **P.REF)
    c.plot([t[k]], [F[k]], "o", ms=4, mfc=P.OURS["color"], mec=P.OURS["color"])
    c.set_xlim(0, t[-1]); c.set_ylim(-11, 9)
    c.set_xlabel(r"time (ms)"); c.set_ylabel("net thrust (kN/m)")
    P.panel(c, "(c)", -0.06, 1.0)
    return fig


def main(src="results/engine_M5.npz"):
    P.apply()
    z = np.load(src)
    ph = phases(z["t"], z["phi"], z["x_sub"])
    n = len(z["t"])
    imgs = []
    for k in list(range(0, n, 2)) + [n - 1] * 8:
        fig = frame(z, k, ph, None)
        buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=100); plt.close(fig)
        imgs.append(Image.open(buf).convert("RGB").quantize(colors=160, method=Image.Quantize.MEDIANCUT))
    os.makedirs("figures", exist_ok=True)
    imgs[0].save("figures/scramjet.gif", save_all=True, append_images=imgs[1:], duration=90, loop=0, optimize=True)
    print("figures/scramjet.gif", len(imgs), "frames", os.path.getsize("figures/scramjet.gif") // 1024, "kB")
    # still frames for checking / the README
    for name, tm in [("scramjet_scram", 9.0), ("scramjet_dual", 15.0), ("scramjet_unstart", 25.5)]:
        k = int(np.argmin(np.abs(z["t"] - tm)))
        fig = frame(z, k, ph, None); fig.savefig(f"figures/{name}.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
