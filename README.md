# ScramPINN

**Reconstructing the shock waves inside a scramjet inlet from a few wall-pressure sensors, using physics-informed neural networks (JAX, GPU).**

![tests](https://github.com/sm-nasim/ScramPINN/actions/workflows/tests.yml/badge.svg)

<p align="center"><img src="figures/unstart.gif" width="85%"></p>
<p align="center"><em>Simulated inlet unstart at Mach 5. The throttle at the end of the duct closes, a normal shock forms
and runs upstream, and within about 6 ms it is pushed out of the inlet. Top: pressure field. Bottom: pressure along
the floor, compared with the normal (started) flow.</em></p>

## The idea in plain words

A **scramjet** is an air-breathing engine for flight at five or more times the speed of sound. It has no
compressor. Instead, the shape of the inlet makes **shock waves** that slow down and compress the air before
it reaches the combustor. Where these shocks sit decides whether the engine works. If they move too far
forward, the engine **unstarts**: the air is pushed out of the inlet and thrust is lost.

In flight you cannot see the shocks. You only have a few **pressure sensors (taps) on the walls**. This project asks:
*from about 15 noisy wall pressures, can we rebuild the whole flow inside the inlet, and work out the flight Mach
number and angle of attack?*

The tool is a **physics-informed neural network (PINN)**: a neural network that describes the flow field,
trained so that it fits the sensor readings *and* obeys the equations of gas dynamics (the Euler equations)
everywhere in the duct.

## What I built

- **CFD solver in JAX (GPU)**: a 2-D compressible-flow (Euler) finite-volume solver for a generic ramp inlet and
  isolator. It matches oblique-shock theory to **0.02%** (ramp pressure 3.0432 against 3.0437; shock angle
  19.42° against 19.38°).
- **Data set**: 121 inlet flows covering Mach 4–7 and angle of attack −2° to 4°, computed on the GPU in about 4 minutes.
- **Forward PINN**: learns the flow from the physics alone. It uses three published techniques for shocks:
  - *weighted equations* (Liu et al., 2024), which stop shocks from dominating the training;
  - *adaptive sampling*, which puts more training points where the error is large;
  - a *control-volume conservation loss*, which checks that mass, momentum and energy balance over small boxes.
- **Inverse problem**: recover the flight condition and the full flow field from noisy wall taps (2% noise), with
  an ensemble of networks to estimate uncertainty.
- **Unstart transient**: a time-accurate simulation of the shock being expelled when the throttle closes (animation above).

## Key results

| | Result |
|---|---|
| CFD solver vs theory | ramp pressure within **0.02%** |
| Forward PINN, improved vs plain | field error cut from 23.5% to **13.8%** (density) and from 36.5% to **20.1%** (pressure) |
| PINN alone, used to infer Mach | **biased**: M = 5.65 for a true M = 5.0, with every fix tried |
| Two-stage method, flight condition | Mach within **0.06** and angle within **0.16°** on 6 test cases |
| Two-stage method + 2 extra taps | missed shock reflection recovered; pressure field error 21% → **15%** |

### Forward PINN: learning the flow from physics alone

<p align="center"><img src="figures/pinn_forward.png" width="90%"></p>
<p align="center"><em>Pressure inside the inlet from (a) CFD, (b) a plain PINN and (c) the improved PINN, and
(d) pressure along the walls. The improved PINN gets the shock pattern right, but its shocks are smoother and
slightly weaker than the CFD's.</em></p>

### Inverse problem: flight condition and flow from wall sensors

<p align="center"><img src="figures/inverse_summary.png" width="90%"></p>
<p align="center"><em>(a, b) Inferred against true Mach number and angle of attack: the CFD-trained network (circles)
is accurate, the PINN alone (square) is biased. (c, d) Floor and ceiling pressure for the design case: the two-stage
PINN (red dashed) fits the sensors (triangles), while the PINN from physics alone (grey) does not.</em></p>

## What I learned (honest findings)

- **PINNs smear shocks.** Even with the best techniques, the network's shocks are spread out and a few percent too
  weak (the ramp shock gives a pressure ratio of 3.04 where theory needs 3.25 at the inferred condition).
- **That error biases the inverse problem.** When the PINN may change the Mach number itself, it does not find the
  true value (5.0). It moves to M ≈ 5.65, where its too-weak shocks happen to match the sensors to within the noise.
  - The ensemble then reports a tight ±0.01: confident and wrong.
  - Weighting, noise-aware losses, perturbed ensembles and a 20× stronger conservation loss did not remove the bias.
  - The diagnosis: at the true Mach the PINN misses the sensors by 21%; at the wrong Mach it fits them to 2%.
- **Splitting the job works.** A small network trained on the CFD data set reads the flight condition from the taps
  accurately. The PINN, given that condition, rebuilds the full field and fits the taps.
- **Where you put sensors matters.** Without a tap near x = 1.12 m the PINN missed a shock reflection completely.
  Two extra taps there brought it back.
- **Inviscid isolator shocks have no stable position.** Without a boundary layer, a normal shock in the isolator
  either runs out of the inlet or is swallowed, so unstart can only be studied as a transient here.

## Run it

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
python experiments/validate_oblique.py                              # CFD vs oblique-shock theory
python experiments/make_dataset.py                                  # 121 CFD cases (GPU, ~4 min)
python experiments/run_pinn.py --case 0 --mode forward --integral   # forward PINN
python experiments/run_pinn.py --case 0 --mode inverse --fixes --seeds 0 1 2 3          # PINN-only inverse
python experiments/baseline_regression.py                           # flight condition from taps
python experiments/run_pinn.py --case 0 --mode assim --fixes --seeds 0 1 2 3            # two-stage method
python experiments/unstart_transient.py && python experiments/animate_unstart.py        # unstart + animation
pytest -q tests
```

Each PINN run takes 7–13 minutes on one A100 slice.

## Repository layout

```
scrampinn/    CFD solver, geometry, shock theory, PINN, plotting style
experiments/  validation, data set, PINN runs, regression baseline, unstart, figures
tests/        automated tests (CPU)
figures/      figures and animation shown above
```

## Limitations

- The flow is 2-D and inviscid: no boundary layers, so no shock/boundary-layer interaction, which is the main cause
  of real unstart.
- No combustion.
- The inlet is a generic shape, not any real vehicle.
- The sensor data is synthetic: CFD plus 2% noise.
- The regression network's uncertainty is too small: its spread is about 0.005 in Mach, but its errors are up to 0.06.

## Credits and license

MIT license (see `LICENSE`). Built with [JAX](https://github.com/jax-ml/jax) and
[Optax](https://github.com/google-deepmind/optax) (Apache-2.0). Weighted-equation idea for shocks in PINNs: Liu et al. (2024). No third-party data is included; all data, figures and results were produced by this code.
