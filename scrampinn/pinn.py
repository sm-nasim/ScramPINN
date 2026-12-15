"""Physics-informed neural network for the steady inlet flow (forward and inverse).

Non-dimensional variables: rho / rho_inf, (u, v) / U_inf, p / (rho_inf U_inf^2).
The network maps (x, y) [m] to (rho, u, v, p); rho and p go through exp() so they
stay positive. Loss terms:

* PDE: residual of the steady 2-D Euler equations in conservation form,
  dF/dx + dG/dy = 0, computed with forward-mode JVPs. Optionally weighted by
  lambda = 1 / (1 + eps (|div u| - div u)), which down-weights the residual
  inside compressive shocks (where a smooth network cannot satisfy the PDE),
  following the weighted-equation PINN of Liu et al. (2024).
* Walls: no penetration, u.n = 0, on floor and ceiling.
* Inflow: the freestream state set by flight Mach number M and flow angle alpha.
* Integral form (optional): for random small control volumes, the net flux
  of mass, momentum and energy through their boundary must vanish. Unlike the
  differential form this stays valid across a shock, so it enforces the
  Rankine-Hugoniot jump conditions (and needs no derivatives).
* Data (inverse mode): wall-pressure taps p/p_inf. With sigma > 0 only the
  misfit beyond the noise level is penalised (discrepancy principle), and with
  perturb each ensemble member fits its own noisy copy of the taps (randomised
  maximum likelihood), so the ensemble spread reflects the measurement noise.

In inverse mode M and alpha are trainable, bounded to the flight envelope by a
sigmoid. Several networks with different seeds are trained at once with vmap;
their spread is the uncertainty.
"""
from dataclasses import dataclass, field
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .geometry import Inlet

GAMMA = 1.4


@dataclass(frozen=True)
class Config:
    width: int = 96
    depth: int = 6
    steps: int = 30000
    lr: float = 1e-3
    n_col: int = 8192
    n_in: int = 1024
    n_wall: int = 2048
    w_bc: float = 10.0
    w_data: float = 10.0
    weighted: bool = True        # weighted-equation residual
    eps: float = 0.3
    rad: bool = True             # residual-based adaptive sampling
    rad_every: int = 2000
    pool: int = 131072
    integral: bool = False       # integral-form (control-volume) conservation loss
    w_int: float = 1.0
    n_box: int = 2048
    sigma: float = 0.0           # tap noise level: data misfit below it is not penalised
    perturb: bool = False        # each ensemble member sees its own noise draw of the taps
    M_range: tuple = (4.0, 7.0)
    a_range: tuple = (-2.0, 4.0)


# ------------------------------------------------------------------ network
def init_mlp(key, width, depth):
    sizes = [2] + [width] * depth + [4]
    ps = []
    for i, (m, n) in enumerate(zip(sizes[:-1], sizes[1:])):
        key, k = jax.random.split(key)
        w = jax.random.normal(k, (m, n)) * np.sqrt(1.0 / m)
        if i == len(sizes) - 2:
            w = w * 0.0           # start from the uniform freestream guess
        ps.append({"w": w, "b": jnp.zeros(n)})
    return ps


def make_model(inlet: Inlet, p_ref):
    L, H = inlet.L, inlet.H

    def net(ps, x, y):
        h = jnp.stack([2 * x / L - 1, 2 * y / H - 1], -1)
        for l in ps[:-1]:
            h = jnp.tanh(h @ l["w"] + l["b"])
        o = h @ ps[-1]["w"] + ps[-1]["b"]
        return jnp.exp(o[..., 0]), 1.0 + o[..., 1], 0.2 * o[..., 2], p_ref * jnp.exp(o[..., 3])

    return net


def fluxes(rho, u, v, p):
    E = p / (GAMMA - 1) + 0.5 * rho * (u * u + v * v)
    F = jnp.stack([rho * u, rho * u * u + p, rho * u * v, u * (E + p)], -1)
    G = jnp.stack([rho * v, rho * u * v, rho * v * v + p, v * (E + p)], -1)
    return F, G


def residual(net, ps, x, y):
    """Euler residual (N, 4) and velocity divergence (N,) at points (x, y)."""
    def FG(x, y):
        rho, u, v, p = net(ps, x, y)
        F, G = fluxes(rho, u, v, p)
        return F, G, u, v
    one, zero = jnp.ones_like(x), jnp.zeros_like(x)
    (F, _, u, _), (dF, _, du, _) = jax.jvp(FG, (x, y), (one, zero))
    (_, G, _, v), (_, dG, _, dv) = jax.jvp(FG, (x, y), (zero, one))
    return dF + dG, du + dv


GL_T = (np.array([-0.8611363116, -0.3399810436, 0.3399810436, 0.8611363116]) + 1) / 2
GL_W = np.array([0.3478548451, 0.6521451549, 0.6521451549, 0.3478548451]) / 2


def integral_residual(net, ps, inlet, key, n_box):
    """Net flux through the boundary of random control volumes, per unit perimeter (N, 4).

    A box spans [x0, x0+hx] in x and [eta0, eta0+heta] in the wall-fitted
    coordinate eta = (y - y_low) / (H - y_low); its side edges are vertical and
    its top/bottom edges follow the walls. 4-point Gauss quadrature per edge.
    """
    k1, k2, k3, k4 = jax.random.split(key, 4)
    hx = jax.random.uniform(k1, (n_box, 1), minval=0.01, maxval=0.05)
    he = jax.random.uniform(k2, (n_box, 1), minval=0.05, maxval=0.25)
    x0 = jax.random.uniform(k3, (n_box, 1), minval=0.0, maxval=1.0) * (inlet.L - hx)
    e0 = jax.random.uniform(k4, (n_box, 1), minval=0.0, maxval=1.0) * (1 - he)
    t, w = jnp.asarray(GL_T)[None], jnp.asarray(GL_W)[None]

    def flux(x, y):
        F, G = fluxes(*net(ps, x.ravel(), y.ravel()))
        return F.reshape(*x.shape, 4), G.reshape(*x.shape, 4)

    def ywall(x, e):
        lo = y_low_j(inlet, x)
        return lo + e * (inlet.H - lo), (1 - e) * floor_slope(inlet, x)

    xs = x0 + t * hx                                    # (N, 4) along top/bottom
    yb, sb = ywall(xs, e0)
    yt, st = ywall(xs, e0 + he)
    Fb, Gb = flux(xs, yb)
    Ft, Gt = flux(xs, yt)
    # top: outward normal up, flux.n ds = (G - F y') dx; bottom: the opposite
    tb = jnp.sum(w[..., None] * ((Gt - Ft * st[..., None]) - (Gb - Fb * sb[..., None])), 1) * hx
    side = 0.0
    lens = 0.0
    for xe, sgn in ((x0, -1.0), (x0 + hx, 1.0)):
        y_lo, _ = ywall(xe, e0)
        y_hi, _ = ywall(xe, e0 + he)
        ys = y_lo + t * (y_hi - y_lo)
        F, _ = flux(jnp.broadcast_to(xe, ys.shape), ys)
        side = side + sgn * jnp.sum(w[..., None] * F, 1) * (y_hi - y_lo)
        lens = lens + (y_hi - y_lo)
    perim = lens + 2 * hx * jnp.sqrt(1 + 0.5 * (sb[:, :1] ** 2 + st[:, :1] ** 2))
    return (tb + side) / perim


# ----------------------------------------------------------------- geometry
def floor_slope(inlet: Inlet, x):
    t = np.tan(np.radians(inlet.ramp_deg))
    d = np.tan(np.radians(inlet.div_deg))
    return jnp.where(x < inlet.x_ramp, 0.0, jnp.where(x < inlet.x_shoulder, t, -d))


def y_low_j(inlet: Inlet, x):
    t = np.tan(np.radians(inlet.ramp_deg))
    rise = t * (inlet.x_shoulder - inlet.x_ramp)
    y = jnp.where(x < inlet.x_ramp, 0.0, t * (x - inlet.x_ramp))
    return jnp.where(x < inlet.x_shoulder, y, rise - np.tan(np.radians(inlet.div_deg)) * (x - inlet.x_shoulder))


def sample_interior(inlet, key, n):
    k1, k2 = jax.random.split(key)
    x = jax.random.uniform(k1, (n,), minval=0.0, maxval=inlet.L)
    eta = jax.random.uniform(k2, (n,))
    lo = y_low_j(inlet, x)
    return x, lo + eta * (inlet.H - lo)


# ------------------------------------------------------------------ training
@dataclass
class Problem:
    inlet: Inlet
    M: float = None              # known flight Mach number (forward) or None (inverse)
    alpha: float = None
    taps_x: np.ndarray = None    # (K,) tap x positions
    taps_wall: np.ndarray = None  # (K,) 0 = floor, 1 = ceiling
    taps_p: np.ndarray = None    # (K,) measured p / p_inf
    extra: dict = field(default_factory=dict)

    @property
    def inverse(self):
        return self.M is None


def bounded(raw, lo, hi):
    return lo + (hi - lo) * jax.nn.sigmoid(raw)


def train(prob: Problem, cfg: Config, seeds=(0,), log_every=2000, verbose=True):
    inlet = prob.inlet
    p_ref = 1.0 / (GAMMA * 5.0**2)
    net = make_model(inlet, p_ref)
    n_mem = len(seeds)

    def init_one(seed):
        k = jax.random.PRNGKey(seed)
        return {"net": init_mlp(k, cfg.width, cfg.depth), "phi": jnp.zeros(2)}

    params = jax.vmap(init_one)(jnp.asarray(seeds))

    def flight(phi):
        if prob.inverse:
            return bounded(phi[0], *cfg.M_range), bounded(phi[1], *cfg.a_range)
        return jnp.asarray(prob.M), jnp.asarray(prob.alpha)

    if prob.taps_x is not None:
        tx = jnp.asarray(prob.taps_x)
        ty = jnp.where(jnp.asarray(prob.taps_wall) == 0, y_low_j(inlet, tx), inlet.H)

    def loss_fn(P, xc, yc, key, tp_m):
        ps, (M, al) = P["net"], flight(P["phi"])
        a = jnp.radians(al)
        # PDE
        R, div = residual(net, ps, xc, yc)
        if cfg.weighted:
            lam = jax.lax.stop_gradient(1.0 / (1.0 + cfg.eps * (jnp.abs(div) - div)))
        else:
            lam = jnp.ones_like(div)
        l_pde = jnp.mean(lam[:, None] * R**2)
        # inflow x = 0
        k1, k2, k3 = jax.random.split(key, 3)
        yi = jax.random.uniform(k1, (cfg.n_in,), minval=0.0, maxval=inlet.H)
        r, u, v, p = net(ps, jnp.zeros_like(yi), yi)
        p_inf = 1.0 / (GAMMA * M**2)
        l_in = jnp.mean((r - 1) ** 2 + (u - jnp.cos(a)) ** 2 + (v - jnp.sin(a)) ** 2 + (jnp.log(p / p_inf)) ** 2)
        # walls
        xf = jax.random.uniform(k2, (cfg.n_wall,), minval=0.0, maxval=inlet.L)
        _, u, v, _ = net(ps, xf, y_low_j(inlet, xf))
        s = floor_slope(inlet, xf)
        l_floor = jnp.mean((v - s * u) ** 2 / (1 + s**2))
        xu = jax.random.uniform(k3, (cfg.n_wall,), minval=0.0, maxval=inlet.L)
        _, _, v, _ = net(ps, xu, jnp.full_like(xu, inlet.H))
        l_ceil = jnp.mean(v**2)
        l_bc = l_in + l_floor + l_ceil
        loss = l_pde + cfg.w_bc * l_bc
        if cfg.integral:
            Ri = integral_residual(net, ps, inlet, jax.random.fold_in(key, 7), cfg.n_box)
            loss = loss + cfg.w_int * jnp.mean(Ri**2)
        l_data = jnp.array(0.0)
        if prob.taps_x is not None:
            _, _, _, pt = net(ps, tx, ty)
            r2 = (jnp.log(pt / p_inf) - tp_m) ** 2
            l_data = jnp.mean(r2)
            loss = loss + cfg.w_data * jnp.mean(jax.nn.relu(r2 - cfg.sigma**2))
        return loss, (l_pde, l_bc, l_data, M, al)

    sched = optax.warmup_cosine_decay_schedule(0.0, cfg.lr, 500, cfg.steps, cfg.lr * 0.01)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched))
    ostate = jax.vmap(opt.init)(params)

    if prob.taps_x is not None:
        rng = np.random.default_rng(99)
        pert = rng.standard_normal((n_mem, len(prob.taps_x))) * (cfg.sigma if cfg.perturb else 0.0)
        TP = jnp.asarray(np.log(prob.taps_p)[None] + pert)
    else:
        TP = jnp.zeros((n_mem, 1))

    @jax.jit
    def step(params, ostate, xc, yc, key):
        keys = jax.random.split(key, n_mem)
        (l, aux), g = jax.vmap(jax.value_and_grad(loss_fn, has_aux=True), in_axes=(0, None, None, 0, 0))(
            params, xc, yc, keys, TP)
        upd, ostate = jax.vmap(opt.update)(g, ostate, params)
        return optax.apply_updates(params, upd), ostate, l, aux

    @jax.jit
    def pool_residual(params, xp, yp):
        def one(P):
            R, _ = residual(net, P["net"], xp, yp)
            return jnp.sum(R**2, -1)
        return jnp.mean(jax.vmap(one)(params), 0)

    key = jax.random.PRNGKey(1234)
    key, kp = jax.random.split(key)
    xp, yp = sample_interior(inlet, kp, cfg.pool)
    prob_w = None
    hist = []
    for it in range(cfg.steps):
        key, kc, ks = jax.random.split(key, 3)
        if cfg.rad and prob_w is not None:
            # half from the residual-weighted distribution, half uniform
            idx = jax.random.choice(kc, cfg.pool, (cfg.n_col // 2,), p=prob_w)
            xu_, yu_ = sample_interior(inlet, ks, cfg.n_col - cfg.n_col // 2)
            xc, yc = jnp.concatenate([xp[idx], xu_]), jnp.concatenate([yp[idx], yu_])
        else:
            xc, yc = sample_interior(inlet, kc, cfg.n_col)
        params, ostate, l, aux = step(params, ostate, xc, yc, ks)
        if cfg.rad and (it + 1) % cfg.rad_every == 0:
            r = pool_residual(params, xp, yp)
            w = r / jnp.mean(r) + 1.0
            prob_w = w / jnp.sum(w)
        if it % log_every == 0 or it == cfg.steps - 1:
            l_pde, l_bc, l_data, M, al = (np.asarray(a) for a in aux)
            hist.append(dict(it=it, loss=np.asarray(l).tolist(), pde=l_pde.tolist(), bc=l_bc.tolist(),
                             data=l_data.tolist(), M=M.tolist(), alpha=al.tolist()))
            if verbose:
                msg = f"it {it:6d}  loss {np.mean(l):.3e}  pde {np.mean(l_pde):.2e}  bc {np.mean(l_bc):.2e}"
                if prob.taps_x is not None:
                    msg += f"  data {np.mean(l_data):.2e}"
                if prob.inverse:
                    msg += f"  M {np.mean(M):.3f}±{np.std(M):.3f}  alpha {np.mean(al):+.2f}±{np.std(al):.2f}"
                print(msg, flush=True)
    return params, net, hist


def predict(params, net, x, y):
    """Ensemble mean and std of (rho, u, v, p) at points x, y."""
    out = jax.vmap(lambda P: jnp.stack(net(P["net"], jnp.asarray(x), jnp.asarray(y))))(params)
    return np.asarray(out.mean(0)), np.asarray(out.std(0))
