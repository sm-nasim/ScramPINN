"""Complete 2-D scramjet flowpath with hydrogen heat release (JAX, GPU).

A generic engine, drawn here with the vehicle body as the lower wall (the figures
flip it so the vehicle is on top, as in the usual schematic):

    forebody: two compression ramps (8 deg + 8 deg) whose shocks meet at the cowl lip at Mach 5
    cowl lip: turns the flow back parallel (cowl shock), closes the duct
    isolator: constant area, separates the inlet from the combustor pressure rise
    combustor: fuel injected across the entrance, slight divergence
    nozzle: the vehicle aft body expands away (single-expansion-ramp nozzle); the cowl ends early

Upper boundary: the cowl wall between the lip and the cowl trailing edge; elsewhere an
open boundary (freestream where the flow comes in, extrapolated where it leaves).

Gas model: perfect gas (gamma = 1.4) with one extra conserved scalar, the fuel mass
fraction Y. Fuel mass is added in the injector band (normal injection: no axial
momentum). Combustion is mixing-limited, which is the usual engineering assumption
for scramjets: fuel burns at rate rho*Y*u/L_mix and releases the lower heating value of
hydrogen. The flame is assumed piloted (no ignition delay). Above about 2700 K the
heat release fades out, a simple stand-in for dissociation of the hot products, which
limits real hydrogen-air flames to roughly 2800-3000 K.

State U = (rho, rho u, rho v, rho E, rho Y), SI units.
"""
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .euler import Freestream, GAMMA, R_AIR, minmod

Q_H2 = 120e6        # J/kg, lower heating value of hydrogen
F_ST = 0.0292       # stoichiometric fuel/air mass ratio, H2-air
G0 = 9.80665


@dataclass(frozen=True)
class Engine:
    L: float = 2.15
    H: float = 0.22             # height of the upper boundary (cowl line)
    x_le: float = 0.10          # vehicle leading edge
    x_r2: float = 0.45          # second ramp
    x_sh: float = 0.75          # end of compression (shoulder)
    ramp1: float = 8.0
    ramp2: float = 8.0          # additional turning
    x_lip: float = 0.785        # cowl lip
    x_comb: float = 1.15        # combustor start (fuel injection)
    x_inj: float = 0.04         # injector band length
    comb_div: float = 3.0       # combustor divergence (deg)
    x_noz: float = 1.55         # nozzle start
    noz_deg: float = 20.0
    x_cte: float = 1.65         # cowl trailing edge
    L_mix: float = 0.20         # mixing length of the burning model
    T_dis: float = 2700.0       # heat release fades out between T_dis and T_dis + 400 K (dissociation)

    def y_low(self, x):
        x = np.asarray(x, float)
        t1, t2 = np.tan(np.radians(self.ramp1)), np.tan(np.radians(self.ramp1 + self.ramp2))
        y1 = t1 * (self.x_r2 - self.x_le)
        y2 = y1 + t2 * (self.x_sh - self.x_r2)
        yc = y2 - np.tan(np.radians(self.comb_div)) * (self.x_noz - self.x_comb)
        y = np.where(x < self.x_le, 0.0, t1 * (x - self.x_le))
        y = np.where(x < self.x_r2, y, y1 + t2 * (x - self.x_r2))
        y = np.where(x < self.x_sh, y, y2)
        y = np.where(x < self.x_comb, y, y2 - np.tan(np.radians(self.comb_div)) * (x - self.x_comb))
        return np.where(x < self.x_noz, y, yc - np.tan(np.radians(self.noz_deg)) * (x - self.x_noz))

    def y_up(self, x):
        return np.full_like(np.asarray(x, float), self.H)

    def cowl(self, x):
        x = np.asarray(x, float)
        return (x >= self.x_lip) & (x <= self.x_cte)


def capture_mdot(eng: Engine, fs: Freestream):
    return fs.rho * fs.u * (eng.H - 0.0)


def prim2cons(r, u, v, p, Y):
    return jnp.stack([r, r * u, r * v, p / (GAMMA - 1) + 0.5 * r * (u * u + v * v), r * Y])


def cons2prim(U):
    r = U[0]
    u, v = U[1] / r, U[2] / r
    p = (GAMMA - 1) * (U[3] - 0.5 * r * (u * u + v * v))
    return r, u, v, p, U[4] / r


def hll(WL, WR, nx, ny):
    def parts(W):
        r, u, v, p, Y = W
        un = u * nx + v * ny
        E = p / (GAMMA - 1) + 0.5 * r * (u * u + v * v)
        U = jnp.stack([r, r * u, r * v, E, r * Y])
        F = jnp.stack([r * un, r * u * un + p * nx, r * v * un + p * ny, (E + p) * un, r * Y * un])
        return U, F, un, jnp.sqrt(GAMMA * p / r)
    UL, FL, unL, cL = parts(WL)
    UR, FR, unR, cR = parts(WR)
    SL = jnp.minimum(unL - cL, unR - cR)
    SR = jnp.maximum(unL + cL, unR + cR)
    Fm = (SR * FL - SL * FR + SL * SR * (UR - UL)) / (SR - SL)
    return jnp.where(SL >= 0, FL, jnp.where(SR <= 0, FR, Fm))


def make_engine_solver(eng: Engine, grid, fs: Freestream, cfl=0.4):
    A = jnp.asarray(grid.area)
    li = jnp.asarray(grid.li)
    njx, njy, lj = jnp.asarray(grid.njx), jnp.asarray(grid.njy), jnp.asarray(grid.lj)
    dy = jnp.asarray(grid.dy)
    W_in = jnp.array([fs.rho, fs.u, fs.v, fs.p, 0.0])
    xc = grid.xc
    # injector band: fuel mass source per unit volume = mdot_f * w
    inj = ((xc >= eng.x_comb) & (xc < eng.x_comb + eng.x_inj)).astype(float)
    w_inj = jnp.asarray(inj / np.sum(inj * grid.area))
    mdot_air = capture_mdot(eng, fs)
    xv_mid = 0.5 * (grid.xv[1:, -1] + grid.xv[:-1, -1])
    cowl = np.pad(eng.cowl(xv_mid), 2, mode="edge")
    cowl = jnp.asarray(cowl)
    # thrust: axial pressure force on the vehicle (lower) wall, gauge pressure
    nfx, lf = jnp.asarray(grid.njx[:, 0]), jnp.asarray(grid.lj[:, 0])

    def ghost(W):
        Ny = W.shape[2]
        left = jnp.broadcast_to(W_in[:, None, None], (5, 2, Ny))
        right = jnp.repeat(W[:, -1:, :], 2, 1)
        W = jnp.concatenate([left, W, right], 1)

        def mirror(Wc, nx, ny):
            r, u, v, p, Y = Wc
            un = u * nx + v * ny
            return jnp.stack([r, u - 2 * un * nx, v - 2 * un * ny, p, Y])
        pad = lambda a: jnp.concatenate([a[:1], a[:1], a, a[-1:], a[-1:]])  # noqa: E731
        nbx, nby = pad(njx[:, 0]), pad(njy[:, 0])
        ntx, nty = pad(njx[:, -1]), pad(njy[:, -1])
        b0, b1 = mirror(W[:, :, 0], nbx, nby), mirror(W[:, :, 1], nbx, nby)
        t0w, t1w = mirror(W[:, :, -1], ntx, nty), mirror(W[:, :, -2], ntx, nty)
        # open boundary: flow entering from above takes the freestream, leaving flow is extrapolated
        top = W[:, :, -1]
        inflow = top[2] < 0.0
        fsb = jnp.broadcast_to(W_in[:, None], top.shape)
        t_open = jnp.where(inflow[None], fsb, top)
        t0 = jnp.where(cowl[None], t0w, t_open)
        t1 = jnp.where(cowl[None], t1w, t_open)
        return jnp.concatenate([b1[:, :, None], b0[:, :, None], W, t0[:, :, None], t1[:, :, None]], 2)

    def rhs(U, phi):
        W = jnp.stack(cons2prim(U))
        G = ghost(W)
        Gi = G[:, :, 2:-2]
        d = minmod(Gi[:, 1:-1] - Gi[:, :-2], Gi[:, 2:] - Gi[:, 1:-1])
        Fi = hll((Gi[:, 1:-1] + 0.5 * d)[:, :-1], (Gi[:, 1:-1] - 0.5 * d)[:, 1:], 1.0, 0.0) * li
        Gj = G[:, 2:-2, :]
        d = minmod(Gj[:, :, 1:-1] - Gj[:, :, :-2], Gj[:, :, 2:] - Gj[:, :, 1:-1])
        Fj = hll((Gj[:, :, 1:-1] + 0.5 * d)[:, :, :-1], (Gj[:, :, 1:-1] - 0.5 * d)[:, :, 1:], njx, njy) * lj
        res = -(Fi[:, 1:] - Fi[:, :-1] + Fj[:, :, 1:] - Fj[:, :, :-1]) / A
        r, u, v, p, Y = W
        # sources: fuel injection and mixing-limited burning
        sm = phi * F_ST * mdot_air * w_inj
        om = r * jnp.clip(Y, 0.0, 1.0) * jnp.maximum(u, 0.0) / eng.L_mix
        om = om * jnp.clip((eng.T_dis + 400.0 - p / (r * R_AIR)) / 400.0, 0.0, 1.0)
        S = jnp.stack([sm, 0 * sm, 0 * sm, Q_H2 * om, sm - om])
        c = jnp.sqrt(GAMMA * p / r)
        dt = cfl / jnp.max((jnp.abs(u) + c) / grid.dx + (jnp.abs(v) + c) / dy)
        return res + S, dt

    @partial(jax.jit, static_argnums=1)
    def advance(U, n, phi, t):
        def step(_, carry):
            U, t = carry
            k1, dt = rhs(U, phi)
            U1 = U + dt * k1
            k2, _ = rhs(U1, phi)
            return 0.5 * (U + U1 + dt * k2), t + dt
        return jax.lax.fori_loop(0, n, step, (U, t))

    @jax.jit
    def thrust(U):
        p = cons2prim(U)[3][:, 0]
        return jnp.sum((p - fs.p) * nfx * lf)          # N per metre span, + = thrust

    def initial():
        Nx, Ny = grid.xc.shape
        return prim2cons(*[jnp.full((Nx, Ny), w) for w in (fs.rho, fs.u, fs.v, fs.p, 0.0)])

    return advance, thrust, initial, mdot_air


def engine_fields(U):
    r, u, v, p, Y = (np.asarray(a) for a in cons2prim(U))
    T = p / (r * R_AIR)
    return dict(rho=r, u=u, v=v, p=p, Y=Y, T=T, M=np.hypot(u, v) / np.sqrt(GAMMA * R_AIR * T))
