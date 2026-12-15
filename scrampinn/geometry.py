"""Generic 2-D scramjet inlet + isolator and its body-fitted grid.

Lower wall: flat lead-in, a single compression ramp, then a diverging isolator
floor. Upper wall: a flat cowl/isolator ceiling with a smooth throttle (a bump
that blocks a fraction tau of the duct height) near the end. All lengths in metres.

          y_up = H  ─────────────────────────────────────────╮_╭─────  (ceiling, throttle)
                      inflow →   oblique shock ↘   reflections …   ↑ throttle   exit
          y_low  ____/‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾  (ramp, isolator floor)

Closing the throttle (raising tau) chokes the duct: a normal shock forms and
moves upstream into the isolator; past a critical tau it crosses the shoulder
into the converging ramp section, where no shock position is stable, and the
inlet unstarts. This is how unstart is triggered in wind-tunnel experiments.

The grid is algebraic: x is uniform and every vertical grid line is split into
Ny equal cells between the two walls, so i-faces are vertical and j-faces follow
the walls.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Inlet:
    L: float = 1.2          # total length
    H: float = 0.20         # ceiling height
    x_ramp: float = 0.05    # ramp start
    x_shoulder: float = 0.40  # ramp end / isolator start
    ramp_deg: float = 10.0  # ramp angle
    div_deg: float = 3.0    # isolator floor divergence (keeps normal shocks stable)
    x_t0: float = 0.95      # throttle start
    x_t1: float = 1.10      # throttle end
    tau: float = 0.0        # throttle blockage: fraction of the local duct height

    def y_low(self, x):
        x = np.asarray(x, float)
        t = np.tan(np.radians(self.ramp_deg))
        rise = t * (self.x_shoulder - self.x_ramp)
        y = np.where(x < self.x_ramp, 0.0, t * (x - self.x_ramp))
        return np.where(x < self.x_shoulder, y, rise - np.tan(np.radians(self.div_deg)) * (x - self.x_shoulder))

    def y_up(self, x):
        x = np.asarray(x, float)
        s = np.clip((x - self.x_t0) / (self.x_t1 - self.x_t0), 0.0, 1.0)
        bump = np.sin(np.pi * s) ** 2
        return self.H - self.tau * bump * (self.H - self.y_low(x))

    @property
    def throat(self):
        return self.H - float(self.y_low(self.x_shoulder))


@dataclass
class Grid:
    xc: np.ndarray      # (Nx, Ny) cell centres
    yc: np.ndarray
    area: np.ndarray    # (Nx, Ny)
    # i-faces (Nx+1, Ny): vertical, normal (1, 0)
    li: np.ndarray
    # j-faces (Nx, Ny+1): unit normal (pointing +eta) and length
    njx: np.ndarray
    njy: np.ndarray
    lj: np.ndarray
    dx: float
    dy: np.ndarray      # (Nx, Ny) local cell height
    xv: np.ndarray      # (Nx+1, Ny+1) vertices
    yv: np.ndarray


def make_grid(inlet: Inlet, Nx=400, Ny=100) -> Grid:
    xv1 = np.linspace(0.0, inlet.L, Nx + 1)
    eta = np.linspace(0.0, 1.0, Ny + 1)
    lo, up = inlet.y_low(xv1), inlet.y_up(xv1)
    xv = np.repeat(xv1[:, None], Ny + 1, 1)
    yv = lo[:, None] + eta[None, :] * (up - lo)[:, None]
    dx = inlet.L / Nx
    h = (up - lo) / Ny                           # vertical face lengths per row of cells
    li = np.repeat(h[:, None], Ny, 1)            # (Nx+1, Ny)
    ddx = xv[1:, :] - xv[:-1, :]                 # (Nx, Ny+1)
    ddy = yv[1:, :] - yv[:-1, :]
    lj = np.hypot(ddx, ddy)
    njx, njy = -ddy / lj, ddx / lj
    area = dx * 0.5 * (h[:-1] + h[1:])[:, None] * np.ones((1, Ny))
    xc = 0.25 * (xv[:-1, :-1] + xv[1:, :-1] + xv[:-1, 1:] + xv[1:, 1:])
    yc = 0.25 * (yv[:-1, :-1] + yv[1:, :-1] + yv[:-1, 1:] + yv[1:, 1:])
    dy = 0.5 * (h[:-1] + h[1:])[:, None] * np.ones((1, Ny))
    return Grid(xc, yc, area, li, njx, njy, lj, dx, dy, xv, yv)
