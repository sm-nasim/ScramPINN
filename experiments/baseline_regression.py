"""Data-driven baseline for the inverse problem: wall taps -> (M, alpha).

A small MLP ensemble is trained on the CFD data set (test cases held out), with
the same 2% tap noise as augmentation. It needs a database of CFD solutions and
returns only the two flight parameters, not the flow field; the PINN needs no
database and returns the whole field. Runs on the CPU.

    JAX_PLATFORMS=cpu python experiments/baseline_regression.py --test 0 74 81 110 70 107
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402

from run_pinn import wall_taps  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="results/dataset.npz")
    ap.add_argument("--test", type=int, nargs="+", default=[0, 74, 81, 110, 70, 107])
    ap.add_argument("--noise", type=float, default=0.02)
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--steps", type=int, default=20000)
    a = ap.parse_args()

    d = np.load(a.data)
    n = len(d["params"])
    train = [k for k in range(n) if k not in a.test]
    clean = np.array([wall_taps(d, k, 0.0, None)[2] for k in range(n)])
    X = np.log(clean)
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6
    Y = d["params"].astype(np.float64)
    ymu, ysd = Y[train].mean(0), Y[train].std(0)

    def init(key, sizes=(15, 64, 64, 2)):
        ps = []
        for m, k in zip(zip(sizes[:-1], sizes[1:]), jax.random.split(key, 3)):
            ps.append({"w": jax.random.normal(k, m) * np.sqrt(1 / m[0]), "b": jnp.zeros(m[1])})
        return ps

    def f(ps, x):
        for l in ps[:-1]:
            x = jnp.tanh(x @ l["w"] + l["b"])
        return x @ ps[-1]["w"] + ps[-1]["b"]

    Xtr, Ytr = jnp.asarray(clean[train]), jnp.asarray((Y[train] - ymu) / ysd)

    def loss(ps, key):
        noisy = Xtr * (1 + a.noise * jax.random.normal(key, Xtr.shape))
        return jnp.mean((f(ps, (jnp.log(noisy) - mu) / sd) - Ytr) ** 2)

    opt = optax.adamw(optax.cosine_decay_schedule(3e-3, a.steps), weight_decay=1e-4)
    P = jax.vmap(init)(jax.random.split(jax.random.PRNGKey(0), a.members))
    S = jax.vmap(opt.init)(P)

    @jax.jit
    def step(P, S, key):
        l, g = jax.vmap(jax.value_and_grad(loss))(P, jax.random.split(key, a.members))
        u, S = jax.vmap(opt.update)(g, S, P)
        return optax.apply_updates(P, u), S, l

    key = jax.random.PRNGKey(1)
    for i in range(a.steps):
        key, k = jax.random.split(key)
        P, S, l = step(P, S, k)
    print(f"train loss {float(l.mean()):.2e}")
    res = {}
    for c in a.test:
        taps = wall_taps(d, c, a.noise, np.random.default_rng(c))[2]          # same noise draw as the PINN
        out = jax.vmap(lambda p: f(p, (np.log(taps) - mu) / sd))(P) * ysd + ymu
        out = np.asarray(out)
        res[c] = dict(M_true=float(Y[c, 0]), a_true=float(Y[c, 1]), M=out[:, 0].tolist(), alpha=out[:, 1].tolist())
        print(f"case {c:3d}: M {Y[c,0]:.3f} -> {out[:,0].mean():.3f} ± {out[:,0].std():.3f}   "
              f"alpha {Y[c,1]:+.2f} -> {out[:,1].mean():+.2f} ± {out[:,1].std():.2f}")
    os.makedirs("results/pinn", exist_ok=True)
    json.dump(res, open("results/pinn/baseline_regression.json", "w"), indent=1)


if __name__ == "__main__":
    main()
