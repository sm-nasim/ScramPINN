# ScramPINN

**A scramjet engine simulated on the GPU, from start-up to unstart, and physics-informed neural networks that rebuild its shock waves from a few wall sensors (JAX).**

![tests](https://github.com/sm-nasim/ScramPINN/actions/workflows/tests.yml/badge.svg)

<p align="center"><img src="figures/scramjet_how_it_works.gif" width="100%"></p>
<p align="center"><em>The simulated Mach 5 hydrogen scramjet, in three stages:
(1) normal operation, where the inlet shocks compress the air and the fuel burns at supersonic speed;
(2) more fuel, where the combustor chokes and a shock moves upstream;
(3) too much fuel, where the shock is thrown out of the inlet and thrust turns into drag (unstart).
Colours are the computed gas temperature, thin dark lines are shock waves, and the white dashes move with the computed air flow.</em></p>

## How a scramjet works, in plain words

A **scramjet** (supersonic-combustion ramjet) is an air-breathing engine for flight at five or more times the speed of
sound. It has **no moving parts**:

1. **Inlet.** The underside of the vehicle is angled (two *ramps*). At Mach 5 this creates **shock waves** that
   slow down and compress the air. The *cowl* closes the duct where the shocks meet.
2. **Isolator.** A straight duct that keeps the combustor's pressure rise from disturbing the inlet.
3. **Combustor.** Hydrogen is injected and burns while the air is **still supersonic**.
4. **Nozzle.** The hot gas expands against the vehicle's tail and pushes it forward.

The danger is **unstart**. If the combustor makes too much pressure (for example, too much fuel), a shock runs
upstream, the inlet stops swallowing air, and thrust turns into a large drag within milliseconds. Pilots and control
systems cannot see the shocks; they only have a few **pressure sensors (taps) on the walls**.

This project does two things:

- **Simulates the whole engine** on the GPU and shows its operating modes, from cold flow to unstart (animation above).
- **Uses physics-informed neural networks (PINNs)** to ask: *from about 15 noisy wall pressures, can we rebuild the
  whole flow and find the flight Mach number and angle?* A PINN is a neural network that describes the flow and is
  trained to fit the sensors *and* obey the gas-dynamics equations (the Euler equations).

## What I built

- **CFD solver in JAX (GPU)**: a 2-D compressible-flow (Euler) finite-volume solver for a generic ramp inlet and
  isolator. It matches oblique-shock theory to **0.02%** (ramp pressure 3.0432 against 3.0437; shock angle
  19.42° against 19.38°).
- **Full engine simulation** (animation above):
  - two-ramp inlet, cowl, isolator, combustor and expansion nozzle;
  - hydrogen injection with mixing-limited burning (an extra transported fuel equation);
  - thrust from the wall pressures;
  - a time-accurate run from cold start through scram mode and dual mode to unstart, in under a minute on one GPU.
- **Data set**: 121 inlet flows covering Mach 4–7 and angle of attack −2° to 4°, computed on the GPU in about 4 minutes.
- **Forward PINN**: learns the flow from the physics alone. It uses three published techniques for shocks:
  - *weighted equations* (Liu et al., 2024), which stop shocks from dominating the training;
  - *adaptive sampling*, which puts more training points where the error is large;
  - a *control-volume conservation loss*, which checks that mass, momentum and energy balance over small boxes.
- **Inverse problem**: recover the flight condition and the full flow field from noisy wall taps (2% noise), with
  an ensemble of networks to estimate uncertainty.

## The engine over time

<p align="center"><img src="figures/scramjet.gif" width="95%"></p>
<p align="center"><em>The same run as data, over 26 ms. (a) Temperature. (b) Pressure. (c) Net thrust: the engine starts cold,
produces thrust once the fuel is on, gives even more thrust in dual mode, and then loses it all when it unstarts.</em></p>

## Key results

| | Result |
|---|---|
| CFD solver vs theory | ramp pressure within **0.02%** |
| Engine, scram mode (fuel φ = 0.25) | net thrust **2.35 kN per metre of span**, specific impulse **≈ 2500 s** |
| Engine, over-fuelled (φ up to 0.8) | shock passes the cowl lip at 18.2 ms and reaches the vehicle nose 4.6 ms later; thrust falls from +6.2 to −9.0 kN/m |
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
- **Too much fuel unstarts the engine, as in real scramjets.** Heat release slows the flow to subsonic in the
  combustor (dual mode), which actually raises thrust, until the pressure rise reaches the inlet and the engine unstarts.
  The safe fuel margin is set by the isolator.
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
python experiments/engine_transient.py                              # full engine run (GPU, ~1 min)
python experiments/animate_schematic.py && python experiments/animate_engine.py         # animations
pytest -q tests
```

Each PINN run takes 7–13 minutes on one A100 slice.

## Repository layout

```
scrampinn/    CFD solver, full engine model, geometry, shock theory, PINN, plotting style
experiments/  validation, engine run, data set, PINN runs, regression baseline, figures
tests/        automated tests (CPU)
figures/      figures and animation shown above
```

## Limitations

- 2-D, inviscid, perfect gas: no boundary layers, turbulence or real-gas chemistry.
- Simple combustion model: mixing-limited and piloted, with fuel spread across the duct.
- Generic shapes, synthetic sensor data (CFD + 2% noise); the PINN part covers the inlet only.

## Credits and license

MIT license (see `LICENSE`). Built with [JAX](https://github.com/jax-ml/jax) and
[Optax](https://github.com/google-deepmind/optax) (Apache-2.0). Weighted-equation idea for shocks in PINNs: Liu et al. (2024). No third-party data is included; all data, figures and results were produced by this code.
