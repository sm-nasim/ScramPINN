"""Explanatory animation of the scramjet, drawn from the simulation (results/engine_M5.npz).

Three stages, each from a full-resolution CFD snapshot: normal scram-mode operation,
over-fuelled dual mode, and unstart. Colour is the computed gas temperature, dark lines are
shock waves (numerical schlieren: large density gradients), and the white tracer particles
move with the computed air velocity.

    python experiments/animate_schematic.py
"""
import io
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrow, Polygon
from PIL import Image
from scipy.ndimage import map_coordinates

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scrampinn import plotting as P  # noqa: E402
from scrampinn.engine import Engine  # noqa: E402

ENG = Engine()
TOP, BOT = 0.17, -0.33
XMIN, XMAX, YMIN, YMAX = -0.06, 2.42, -0.50, 0.44
FLOW = LinearSegmentedColormap.from_list("flow", ["#1d4f91", "#3f86cc", "#8cc8ee", "#dff1fa", "#ffe9a3",
                                                  "#ffbf47", "#ff8a2a", "#e8432a", "#b51a1a"])
SHOCK = LinearSegmentedColormap.from_list("shock", [(0.05, 0.1, 0.3, 0.0), (0.05, 0.1, 0.3, 0.65)])
TMIN, TMAX = 200.0, 2600.0
BG = "#f3f6fa"
INK = "#1f2a36"

STAGES = [
    dict(i=0, title="Normal operation: scram mode (hydrogen, equivalence ratio 0.25)",
         below=[("Air enters\n(Mach 5)", (0.06, -0.12), (0.05, -0.40)),
                ("Oblique shock\nwaves", (0.52, -0.13), (0.45, -0.40)),
                ("Cowl lip", (ENG.x_lip, -0.225), (0.86, -0.40)),
                ("Supersonic\ncombustion", (1.40, -0.18), (1.38, -0.40)),
                ("Supersonic\nexhaust", (2.05, -0.08), (1.98, -0.40))]),
    dict(i=1, title="More fuel (0.70): the combustor chokes and a shock moves upstream (dual mode)",
         below=[("Air enters\n(Mach 5)", (0.06, -0.12), (0.05, -0.40)),
                ("Shock pushed\nupstream", (1.14, -0.18), (0.86, -0.40)),
                ("Subsonic\ncombustion", (1.42, -0.18), (1.38, -0.40)),
                ("Exhaust", (2.05, -0.08), (1.98, -0.40))]),
    dict(i=2, title="Too much fuel (0.80): the shock is thrown out of the inlet (unstart)",
         below=[("Shock expelled\nahead of the inlet", (0.12, -0.10), (0.18, -0.40)),
                ("Air spills\naround the cowl", (0.80, -0.23), (0.86, -0.40)),
                ("Thrust lost", (1.70, -0.10), (1.70, -0.40))])]

ABOVE = [("Forebody\ncompression ramps", (0.42, -0.046), (0.38, 0.34)),
         ("Isolator", (0.95, -0.12), (0.92, 0.34)),
         ("Hydrogen fuel\ninjectors", (ENG.x_comb + 0.015, -0.13), (1.25, 0.34)),
         ("Combustor", (1.38, -0.12), (1.58, 0.34)),
         ("Expansion\nnozzle", (1.85, -0.02), (1.98, 0.34))]


def vehicle_top(x):
    return np.minimum(TOP, np.tan(np.radians(9.0)) * (x - ENG.x_le))


def schlieren(rho, dx, dy):
    gi = np.gradient(rho, axis=0) / dx
    gj = np.gradient(rho, axis=1) / dy
    s = np.hypot(gi, gj) / rho
    s = np.log1p(s / np.percentile(s, 60))
    return np.clip(s / np.percentile(s, 99.5), 0, 1) ** 1.6


class Particles:
    """Tracers inside the engine (advected with the CFD velocity) and in the outer stream (straight)."""

    def __init__(self, z, n=380, seed=0):
        self.rng = np.random.default_rng(seed)
        self.xc = z["xc_full"][:, 0]
        self.Nx, self.Ny = z["xc_full"].shape
        self.dx = ENG.L / self.Nx
        self.uinf = float(z["u_inf"])
        self.n = n
        self.x = self.rng.uniform(0, ENG.L, n)
        self.y = self.rng.uniform(-0.06, 0.32, n)          # solver coordinates
        self.hist = [np.c_[self.x, self.y]] * 2

    def set_field(self, u, v):
        self.u, self.v = u, v

    def inside(self, x, y):
        lo = ENG.y_low(np.clip(x, 0, ENG.L))
        return (y >= lo) & (y <= ENG.H) & (x >= 0) & (x <= ENG.L), lo

    def vel(self, x, y):
        ins, lo = self.inside(x, y)
        i = x / self.dx - 0.5
        j = (y - lo) / (ENG.H - lo) * self.Ny - 0.5
        c = np.vstack([np.clip(i, 0, self.Nx - 1), np.clip(j, 0, self.Ny - 1)])
        u = map_coordinates(self.u, c, order=1, mode="nearest")
        v = map_coordinates(self.v, c, order=1, mode="nearest")
        return np.where(ins, u, self.uinf), np.where(ins, v, 0.0)

    def step(self, dt, sub=4):
        h = dt / sub
        for _ in range(sub):
            u1, v1 = self.vel(self.x, self.y)
            u2, v2 = self.vel(self.x + h * u1, self.y + h * v1)
            self.x = self.x + 0.5 * h * (u1 + u2)
            self.y = self.y + 0.5 * h * (v1 + v2)
            ins, lo = self.inside(self.x, self.y)
            self.y = np.where(ins, np.clip(self.y, lo + 1e-3, None), self.y)
        out = (self.x > ENG.L) | (self.x < -0.01) | (self.y < -0.07) | (self.y > 0.34)
        # flow below the vehicle wall is not part of the picture (behind the vehicle body)
        lo = ENG.y_low(np.clip(self.x, 0, ENG.L))
        out |= (self.x > ENG.x_le) & (self.y < lo - 0.002)
        k = int(out.sum())
        self.x[out] = self.rng.uniform(-0.01, 0.04, k)
        self.y[out] = self.rng.uniform(-0.06, 0.32, k)
        self.hist = self.hist[1:] + [np.c_[self.x, self.y]]
        self.hist = [np.where(out[:, None], self.hist[-1], hh) for hh in self.hist]


def metal(ax, poly, z=4):
    """Fill a polygon with a brushed-metal vertical gradient (cutaway look)."""
    ax.add_patch(poly)
    ys = poly.get_xy()[:, 1]
    g = np.linspace(0, 1, 256)[:, None]
    g = 0.55 + 0.35 * np.sin(np.pi * g) ** 0.6
    im = ax.imshow(np.repeat(g, 2, 1), cmap="Greys_r", vmin=0, vmax=1.15, aspect="auto",
                   extent=(XMIN, XMAX, ys.min(), ys.max()), zorder=z, interpolation="bicubic")
    im.set_clip_path(poly)
    ax.add_patch(Polygon(poly.get_xy(), closed=True, fc="none", ec="#4a5260", lw=0.9, zorder=z + 0.1))


def leader(ax, txt, xy, xyt):
    ax.annotate(txt, xy=xy, xytext=xyt, fontsize=8.5, color=INK, ha="center", va="center", zorder=8,
                arrowprops=dict(arrowstyle="-", color="#4a5260", lw=0.8, shrinkA=6, shrinkB=0))
    ax.plot(*xy, "o", ms=3.2, color=INK, zorder=8)


def draw(z, st, parts, k_frame, thrust):
    S = z["snaps"][st["i"]]
    rho, T = S[0], S[4]
    xv, yv = z["xv_full"], z["yv_full"]
    fig = plt.figure(figsize=(10, 4.0), facecolor=BG)
    ax = fig.add_axes([0.0, 0.0, 0.9, 0.9], facecolor=BG)
    ax.set_xlim(XMIN, XMAX); ax.set_ylim(YMIN, YMAX); ax.set_aspect("equal"); ax.set_axis_off()
    m = ax.pcolormesh(z["xc_full"], -z["yc_full"], T, cmap=FLOW, vmin=TMIN, vmax=TMAX, shading="gouraud", zorder=1, rasterized=True)
    sch = schlieren(rho, ENG.L / rho.shape[0], np.abs(np.diff(yv, axis=1))[:-1])
    ax.pcolormesh(xv, -yv, sch, cmap=SHOCK, vmin=0, vmax=1, shading="flat", zorder=2, rasterized=True)
    ins, _ = parts.inside(parts.x, parts.y)
    segs = np.stack([np.c_[h[:, 0], -h[:, 1]] for h in parts.hist], 1)[ins]
    ax.add_collection(LineCollection(segs, colors=(1, 1, 1, 0.6), linewidths=0.9, zorder=3))
    fade = np.linspace(1, 0, 64)[None, :] ** 1.5
    ax.imshow(np.dstack([np.full((1, 64, 3), np.array(matplotlib.colors.to_rgb(BG))), fade[..., None]]),
              extent=(-0.002, 0.13, -0.225, 0.005), aspect="auto", zorder=3.5)
    # vehicle body and cowl (metal)
    x = np.linspace(ENG.x_le, ENG.L, 500)
    metal(ax, Polygon(np.c_[np.r_[x, x[::-1]], np.r_[-ENG.y_low(x), vehicle_top(x[::-1])]], closed=True,
                      fc="#9aa2ad", ec="none", zorder=4))
    yc = -ENG.H
    metal(ax, Polygon([[ENG.x_lip, yc], [ENG.x_cte, yc], [ENG.x_cte - 0.05, yc - 0.035],
                       [ENG.x_lip + 0.14, yc - 0.035]], closed=True, fc="#9aa2ad", ec="none", zorder=4))
    # fuel injection (pulsing)
    a = 0.5 + 0.5 * np.sin(2 * np.pi * k_frame / 8)
    for xi in (ENG.x_comb + 0.005, ENG.x_comb + 0.025):
        y0 = -ENG.y_low(xi)
        ax.add_patch(FancyArrow(xi, y0 - 0.002, 0.012, -0.03, width=0.005, head_width=0.014, head_length=0.012,
                                color=(0.1, 0.75, 0.3, a), lw=0, zorder=6))
    # direction of flight and exhaust arrows
    ax.add_patch(FancyArrow(0.42, 0.24, -0.34, 0, width=0.022, head_width=0.06, head_length=0.06,
                            color="#3f86cc", zorder=6))
    ax.text(0.30, 0.185, "Direction of flight", fontsize=8.5, color=INK, ha="center", zorder=8)
    ax.add_patch(FancyArrow(2.17, 0.0, 0.17, 0, width=0.03, head_width=0.08, head_length=0.06,
                            color="#e8432a", zorder=6))
    ax.text(2.25, -0.08, "Exhaust", fontsize=8.5, color=INK, ha="center", zorder=8)
    for txt, xy, xyt in ABOVE + st["below"]:
        leader(ax, txt, xy, xyt)
    F = thrust / 1e3
    fig.text(0.015, 0.965, "SCRAMJET ENGINE", fontsize=15, color="#1d4f91", ha="left", va="center",
             fontweight="bold")
    fig.text(0.015, 0.905, st["title"], fontsize=9.5, color=INK, ha="left", va="center")
    col = "#1b7f3b" if F >= 0 else "#c0282d"
    fig.text(0.985, 0.965, f"net thrust {F:+.1f} kN/m" + ("" if F >= 0 else "  (drag)"), fontsize=9.5,
             color=col, ha="right", va="center", fontweight="bold")
    cax = fig.add_axes([0.915, 0.22, 0.012, 0.52])
    cb = fig.colorbar(m, cax=cax, ticks=[500, 1000, 1500, 2000, 2500])
    cb.set_label("gas temperature (K)", fontsize=8); cb.ax.tick_params(labelsize=7.5)
    fig.text(0.015, 0.03, "Flow computed with the 2-D Euler solver in this repository (Mach 5, hydrogen fuel). "
             "Thin dark lines are shock waves; white dashes follow the air.", fontsize=7.5, color="0.4", ha="left")
    return fig


def main(src="results/engine_M5.npz", out="figures/scramjet_how_it_works.gif", per_stage=38):
    P.apply()
    z = np.load(src)
    t, F = z["t"], z["thrust"]
    parts = Particles(z)
    dt = 1.4e-5                                          # physical time per animation frame (s)
    imgs = []
    for si, st in enumerate(STAGES):
        S = z["snaps"][st["i"]]
        parts.set_field(S[1], S[2])
        if si == 0:
            for _ in range(170):                          # fill the engine with tracers before recording
                parts.step(dt)
        thrust = float(np.interp(z["snap_t"][st["i"]], t, F))
        for k in range(per_stage):
            parts.step(dt)
            fig = draw(z, st, parts, k, thrust)
            buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=105, facecolor=BG); plt.close(fig)
            imgs.append(Image.open(buf).convert("RGB").quantize(colors=255, method=Image.Quantize.MEDIANCUT))
        imgs += [imgs[-1]] * 6
    os.makedirs("figures", exist_ok=True)
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=70, loop=0, optimize=True)
    for name, k in (("scram", 20), ("dual", per_stage + 6 + 20), ("unstart", 2 * (per_stage + 6) + 20)):
        imgs[k].convert("RGB").save(f"figures/how_{name}.png")
    print(out, len(imgs), "frames", os.path.getsize(out) // 1024, "kB")


if __name__ == "__main__":
    main()
