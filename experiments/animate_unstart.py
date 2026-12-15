"""Animated GIF of the throttle-induced unstart transient (journal style, white background).

Top: static pressure field log10(p/p_inf). Bottom: floor wall pressure at the current
instant, with the started-flow profile for reference.

    python experiments/animate_unstart.py
"""
import io
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scrampinn import plotting as P  # noqa: E402


def main(src="results/unstart_M5.npz", out="figures/unstart.gif", step=2):
    P.apply()
    z = np.load(src)
    xv, yv, xc = z["xv"], z["yv"], z["xc"][:, 0]
    pr = z["frames"][:, 3] / float(z["p_inf"])
    t, xs = z["t"] * 1e3, z["shock_x"]
    lp = np.log10(pr)
    vmin, vmax = 0.0, float(np.percentile(lp, 99.5))
    pmax = float(pr[:, :, 0].max()) * 1.05

    imgs = []
    for k in list(range(0, len(t), step)) + [len(t) - 1] * 6:
        fig, ax = plt.subplots(2, 1, figsize=(6.4, 4.2), gridspec_kw=dict(height_ratios=[1.15, 1]))
        a = ax[0]
        m = a.pcolormesh(xv, yv, lp[k], cmap="magma_r", vmin=vmin, vmax=vmax, shading="flat",
                         rasterized=True)
        a.plot(xv[:, 0], yv[:, 0], "k", lw=0.8); a.plot(xv[:, -1], yv[:, -1], "k", lw=0.8)
        a.set_aspect("equal"); a.set_xlim(0, xv.max()); a.set_ylabel(r"$y$ (m)")
        a.tick_params(labelbottom=False)
        cax = a.inset_axes([1.015, 0.0, 0.018, 1.0])
        cb = fig.colorbar(m, cax=cax)
        cb.set_label(r"$\log_{10}(p/p_\infty)$")
        state = "started" if np.isnan(xs[k]) else ("unstarted" if xs[k] < 0.01 else
                                                   f"normal shock at $x$ = {xs[k]:.2f} m")
        a.set_title(rf"$M_\infty = 5$, throttle closing   $t$ = {t[k]:5.2f} ms   ({state})",
                    fontsize=8.5, loc="left")
        b = ax[1]
        b.plot(xc, pr[0, :, 0], **P.OTHER, label="started flow ($t$ = 0)")
        b.plot(xc, pr[k, :, 0], **P.REF, label="current")
        b.set_xlim(0, xv.max()); b.set_yscale("log"); b.set_ylim(0.5, pmax * 1.6)
        b.set_xlabel(r"$x$ (m)"); b.set_ylabel(r"floor $p/p_\infty$")
        b.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, borderaxespad=0.2)
        fig.tight_layout()
        buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=110); plt.close(fig)
        imgs.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=128))
    os.makedirs("figures", exist_ok=True)
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=110, loop=0, optimize=True)
    imgs[len(imgs) // 2].convert("RGB").save("figures/unstart_frame.png")
    print(out, len(imgs), "frames", os.path.getsize(out) // 1024, "kB")


if __name__ == "__main__":
    main()
