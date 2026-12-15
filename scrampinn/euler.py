"""2-D compressible Euler solver on the inlet's body-fitted grid (JAX, GPU).

Finite volumes, MUSCL reconstruction of primitive variables with the minmod
limiter in each index direction, HLL flux, SSP-RK2 pseudo-time stepping to a
steady state with a global CFL time step.

Boundaries: supersonic inflow (left), slip walls (bottom and top: the ghost
state mirrors the normal velocity), outflow (right): zero-gradient, except that
where the exit is subsonic and a back pressure is given, the ghost pressure
is set to it (a supersonic exit cannot feel it). Raising the back pressure pushes a normal shock upstream: unstart.

State U = (rho, rho u, rho v, rho E), shape (4, Nx, Ny), SI units, perfect gas.
"""
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .geometry import Grid

GAMMA = 1.4
R_AIR = 287.0


@dataclass(frozen=True)
class Freestream:
    M: float = 5.0
    p: float = 2500.0      # Pa  (about 25 km altitude)
    T: float = 220.0       # K
    alpha: float = 0.0     # flow angle [deg], positive = flow toward the cowl/ceiling

    @property
    def rho(self):
        return self.p / (R_AIR * self.T)

    @property
    def speed(self):
        return self.M * np.sqrt(GAMMA * R_AIR * self.T)

    @property
    def u(self):
        return self.speed * np.cos(np.radians(self.alpha))

    @property
    def v(self):
        return self.speed * np.sin(np.radians(self.alpha))


def prim2cons(rho, u, v, p):
    return jnp.stack([rho, rho * u, rho * v, p / (GAMMA - 1) + 0.5 * rho * (u * u + v * v)])


def cons2prim(U):
    rho = U[0]
    u, v = U[1] / rho, U[2] / rho
    p = (GAMMA - 1) * (U[3] - 0.5 * rho * (u * u + v * v))
    return rho, u, v, p


def minmod(a, b):
    return jnp.where(a * b > 0, jnp.sign(a) * jnp.minimum(jnp.abs(a), jnp.abs(b)), 0.0)


def hll(WL, WR, nx, ny):
    """HLL flux through a face with unit normal (nx, ny). W = (rho, u, v, p)."""
    def parts(W):
        r, u, v, p = W
        un = u * nx + v * ny
        E = p / (GAMMA - 1) + 0.5 * r * (u * u + v * v)
        U = jnp.stack([r, r * u, r * v, E])
        F = jnp.stack([r * un, r * u * un + p * nx, r * v * un + p * ny, (E + p) * un])
        return U, F, un, jnp.sqrt(GAMMA * p / r)

    UL, FL, unL, cL = parts(WL)
    UR, FR, unR, cR = parts(WR)
    SL = jnp.minimum(unL - cL, unR - cR)
    SR = jnp.maximum(unL + cL, unR + cR)
    Fm = (SR * FL - SL * FR + SL * SR * (UR - UL)) / (SR - SL)
    return jnp.where(SL >= 0, FL, jnp.where(SR <= 0, FR, Fm))


def make_solver(grid: Grid, fs: Freestream, p_back=None, cfl=0.45):
    A = jnp.asarray(grid.area)
    li = jnp.asarray(grid.li)
    njx, njy, lj = jnp.asarray(grid.njx), jnp.asarray(grid.njy), jnp.asarray(grid.lj)
    W_in = jnp.array([fs.rho, fs.u, fs.v, fs.p])
    dy = jnp.asarray(grid.dy)
    pb = None if p_back is None else float(p_back)

    def ghost(W):
        """Pad primitive state (4, Nx, Ny) with two ghost layers on every side."""
        Nx, Ny = W.shape[1:]
        # x direction: inflow / outflow
        left = jnp.broadcast_to(W_in[:, None, None], (4, 2, Ny))
        right = jnp.repeat(W[:, -1:, :], 2, 1)
        if pb is not None:
            # characteristic outflow: a subsonic exit takes the back pressure,
            # a supersonic exit cannot feel it and is extrapolated
            r, u, v, p = right
            Mx = u / jnp.sqrt(GAMMA * p / r)
            right = jnp.stack([r, u, v, jnp.where(Mx < 1.0, pb, p)])
        W = jnp.concatenate([left, W, right], 1)                     # (4, Nx+4, Ny)

        # y direction: slip walls, mirror normal velocity with the wall-face normal
        def mirror(Wc, nx, ny):
            r, u, v, p = Wc
            un = u * nx + v * ny
            return jnp.stack([r, u - 2 * un * nx, v - 2 * un * ny, p])
        pad = lambda a: jnp.concatenate([a[:1], a[:1], a, a[-1:], a[-1:]])  # noqa: E731
        nbx, nby = pad(njx[:, 0]), pad(njy[:, 0])
        ntx, nty = pad(njx[:, -1]), pad(njy[:, -1])
        b0, b1 = mirror(W[:, :, 0], nbx, nby), mirror(W[:, :, 1], nbx, nby)
        t0, t1 = mirror(W[:, :, -1], ntx, nty), mirror(W[:, :, -2], ntx, nty)
        return jnp.concatenate([b1[:, :, None], b0[:, :, None], W, t0[:, :, None], t1[:, :, None]], 2)

    def rhs(U):
        W = jnp.stack(cons2prim(U))
        G = ghost(W)                                                  # (4, Nx+4, Ny+4)
        # i-direction faces
        Gi = G[:, :, 2:-2]
        d = minmod(Gi[:, 1:-1] - Gi[:, :-2], Gi[:, 2:] - Gi[:, 1:-1])
        L = (Gi[:, 1:-1] + 0.5 * d)[:, :-1]
        R = (Gi[:, 1:-1] - 0.5 * d)[:, 1:]
        Fi = hll(L, R, 1.0, 0.0) * li                                 # (4, Nx+1, Ny)
        # j-direction faces
        Gj = G[:, 2:-2, :]
        d = minmod(Gj[:, :, 1:-1] - Gj[:, :, :-2], Gj[:, :, 2:] - Gj[:, :, 1:-1])
        L = (Gj[:, :, 1:-1] + 0.5 * d)[:, :, :-1]
        R = (Gj[:, :, 1:-1] - 0.5 * d)[:, :, 1:]
        Fj = hll(L, R, njx, njy) * lj                                 # (4, Nx, Ny+1)
        res = -(Fi[:, 1:] - Fi[:, :-1] + Fj[:, :, 1:] - Fj[:, :, :-1]) / A
        r, u, v, p = W
        c = jnp.sqrt(GAMMA * p / r)
        dt = cfl / jnp.max((jnp.abs(u) + c) / grid.dx + (jnp.abs(v) + c) / dy)
        return res, dt

    @partial(jax.jit, static_argnums=1)
    def advance(U, n):
        def step(_, carry):
            U, _ = carry
            k1, dt = rhs(U)
            U1 = U + dt * k1
            k2, _ = rhs(U1)
            Un = 0.5 * (U + U1 + dt * k2)
            return Un, jnp.sqrt(jnp.mean(((Un - U)[0] / (dt * fs.rho)) ** 2))
        return jax.lax.fori_loop(0, n, step, (U, jnp.array(0.0, U.dtype)))

    def initial():
        Nx, Ny = grid.xc.shape
        return prim2cons(*[jnp.full((Nx, Ny), w) for w in (fs.rho, fs.u, fs.v, fs.p)])

    return advance, initial


def solve(grid, fs, p_back=None, U0=None, max_iter=60000, chunk=2000, tol=2e-5, verbose=True, cfl=0.45,
          min_iter=6000):
    """March to a steady state.

    Convergence is measured physically: the largest change of density over one
    chunk of iterations, relative to the freestream density. (The RMS residual
    can stall at a low level from limiter switching at shocks even when the
    flow no longer changes.) Returns (U, history of (iteration, max change)).
    """
    advance, initial = make_solver(grid, fs, p_back, cfl)
    U = initial() if U0 is None else U0
    hist = []
    for it in range(0, max_iter, chunk):
        U_old = U
        U, _ = advance(U, chunk)
        ch = float(jnp.max(jnp.abs(U[0] - U_old[0]))) / fs.rho
        hist.append((it + chunk, ch))
        if verbose:
            print(f"  iter {it+chunk:6d}  max density change {ch:.2e}", flush=True)
        if not np.isfinite(ch):
            raise FloatingPointError("solver diverged")
        if ch < tol * chunk / 2000 and it + chunk >= min_iter:
            break
    return U, hist


def insert_normal_shock(U, grid, x0):
    """Replace the flow downstream of x0 by the state behind a normal shock
    (Rankine-Hugoniot jump on the local x-velocity), giving a subsonic exit
    from which a back-pressure solution can start."""
    rho, u, v, p = cons2prim(U)
    c = jnp.sqrt(GAMMA * p / rho)
    M = jnp.maximum(u / c, 1.0)
    pr = 1 + 2 * GAMMA / (GAMMA + 1) * (M**2 - 1)
    rr = (GAMMA + 1) * M**2 / ((GAMMA - 1) * M**2 + 2)
    m = jnp.asarray(grid.xc > x0)
    return prim2cons(jnp.where(m, rho * rr, rho), jnp.where(m, u / rr, u), v, jnp.where(m, p * pr, p))


def fields(U):
    rho, u, v, p = (np.asarray(a) for a in cons2prim(U))
    T = p / (rho * R_AIR)
    M = np.hypot(u, v) / np.sqrt(GAMMA * R_AIR * T)
    return dict(rho=rho, u=u, v=v, p=p, T=T, M=M)
