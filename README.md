# physics-playground

Physics simulations in Python with clear plots and checks against known analytical solutions. The first version implements three fixed-step integrators (Euler, semi-implicit Euler, RK4) and uses them for the harmonic oscillator, the simple pendulum and projectile motion with drag. Each numerical result is compared with an analytical solution or with a conserved quantity, and the measured errors are reported below.

This repository continues the line of [process-simulator](https://github.com/Adam-Xsi/process-simulator) and is part of the study log in [learning-in-public](https://github.com/Adam-Xsi/learning-in-public).

## Simulations

| Model | Method | Checked against | Figure |
| --- | --- | --- | --- |
| Harmonic oscillator | Euler, semi-implicit Euler, RK4 | Exact solution x = cos(t), energy | [convergence_order.png](figures/convergence_order.png), [energy_drift.png](figures/energy_drift.png) |
| Simple pendulum | RK4 | Small-angle solution, exact period from the elliptic integral | [pendulum.png](figures/pendulum.png) |
| Projectile, no drag | RK4 | Exact parabola and range | [projectile_drag.png](figures/projectile_drag.png) |
| Projectile, linear drag | RK4 | Exact solution with linear drag, range without drag | [projectile_drag.png](figures/projectile_drag.png) |
| Projectile, quadratic drag | RK4 | Range without drag | [projectile_drag.png](figures/projectile_drag.png) |

## Numerical methods and their accuracy

The state of each mechanics model is stored as `[positions..., velocities...]`.

- **Euler**: `y[n+1] = y[n] + dt * f(t[n], y[n])`. First order.
- **Semi-implicit Euler**: the velocity is updated first, then the position is updated with the new velocity. First order, but symplectic, so the energy stays bounded instead of growing.
- **RK4**: the classic four-stage Runge-Kutta method. Fourth order.

### Convergence on the harmonic oscillator

The error is the maximum Euclidean distance between the numerical state `[x, v]` and the exact state over `0 <= t <= 10`, with `x(0) = 1`, `v(0) = 0` and `omega = 1`. The order is the slope of a straight-line fit of log(error) against log(dt) for dt = 0.1, 0.05, ..., 0.003125.

| Method | Error at dt = 0.1 | Error at dt = 0.003125 | Measured order | Expected order |
| --- | --- | --- | --- | --- |
| Euler | 6.460e-01 | 1.575e-02 | 1.07 | 1 |
| Semi-implicit Euler | 5.330e-02 | 1.566e-03 | 1.02 | 1 |
| RK4 | 8.333e-06 | 7.946e-12 | 4.00 | 4 |

At the same step size, semi-implicit Euler is about 10 times more accurate than explicit Euler, and RK4 is more accurate by several orders of magnitude.

### Energy drift

Relative energy change `(E(t) - E(0)) / E(0)` of the harmonic oscillator over `0 <= t <= 200` (about 32 periods) with dt = 0.05.

| Method | Max absolute relative drift | Relative drift at t = 200 |
| --- | --- | --- |
| Euler | 2.175e+04 | +2.175e+04 |
| Semi-implicit Euler | 2.564e-02 | +2.274e-02 |
| RK4 | 8.678e-07 | -8.678e-07 |

Explicit Euler gains energy without bound. Semi-implicit Euler oscillates within about 2.6 percent of the initial energy. RK4 loses energy slowly; the loss is small here but grows with time.

### Pendulum

The nonlinear pendulum is integrated with RK4 at dt = 0.001 s for L = 1 m and g = 9.81 m/s^2, released from rest. The small-angle period is T0 = 2.006067 s. The deviation column is the largest difference between the numerical angle and the small-angle solution over `0 <= t <= 20 s`.

| Release angle | Period, exact (s) | Period, RK4 (s) | Period / T0 | Max deviation from small-angle solution (rad) |
| --- | --- | --- | --- | --- |
| 1 deg | 2.006105 | 2.006105 | 1.0000 | 2.036e-05 |
| 5 deg | 2.007022 | 2.007022 | 1.0005 | 2.545e-03 |
| 10 deg | 2.009893 | 2.009893 | 1.0019 | 2.037e-02 |
| 20 deg | 2.021451 | 2.021451 | 1.0077 | 1.621e-01 |
| 45 deg | 2.086256 | 2.086256 | 1.0400 | 1.466e+00 |
| 90 deg | 2.367842 | 2.367842 | 1.1803 | 3.121e+00 |

The period measured from zero crossings of the RK4 solution agrees with the exact period from the complete elliptic integral to a maximum relative error of 5.0e-12 over release angles from 1 to 150 degrees. At 10 degrees the period is 0.19 percent longer than T0; at 90 degrees it is 18 percent longer. The growing deviation from the small-angle solution comes mostly from this phase difference.

### Projectile with drag

Launch at 50 m/s and 45 degrees, mass 1 kg, landing on level ground. Without drag the analytic range is 254.842 m; RK4 with dt = 0.001 s gives 254.842 m, and its largest position error along the flight is 2.4e-12 m.

| Drag model | Coefficient | Range (m) | Range / range without drag |
| --- | --- | --- | --- |
| Linear, F = -b v | b = 0.05 kg/s | 204.339 | 0.802 |
| Linear, F = -b v | b = 0.1 kg/s | 169.116 | 0.664 |
| Linear, F = -b v | b = 0.25 kg/s | 108.550 | 0.426 |
| Quadratic, F = -c \|v\| v | c = 0.005 kg/m | 136.265 | 0.535 |
| Quadratic, F = -c \|v\| v | c = 0.01 kg/m | 97.417 | 0.382 |
| Quadratic, F = -c \|v\| v | c = 0.02 kg/m | 64.434 | 0.253 |

The RK4 solution with linear drag matches the exact linear-drag trajectory to 5.6e-12 m. The two drag models use coefficients with different units, so rows with linear and quadratic drag should not be compared with each other directly.

All numbers in this README are written by `make_figures.py` to [figures/results.json](figures/results.json).

## Quickstart

The pinned dependencies in `requirements.txt` need Python 3.12 or newer.

```bash
git clone https://github.com/Adam-Xsi/physics-playground.git
cd physics-playground
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

python make_figures.py      # writes figures/*.png and figures/results.json
python -m pytest            # runs the tests
```

Example:

```python
import math
from physics_playground.mechanics.pendulum import simulate_pendulum, measured_period

ts, ys = simulate_pendulum(math.radians(45), t_end=60.0, dt=0.001, method="rk4")
print(measured_period(ts, ys[:, 0]))  # 2.086256 s
```

## Gallery

![Convergence order on the harmonic oscillator](figures/convergence_order.png)

![Energy drift of the harmonic oscillator](figures/energy_drift.png)

![Pendulum compared with the small-angle solution](figures/pendulum.png)

![Projectile trajectories with and without drag](figures/projectile_drag.png)

## Structure

```
physics-playground/
  src/physics_playground/
    integrators.py          Euler, semi-implicit Euler, RK4, order fit
    mechanics/
      pendulum.py           harmonic oscillator, pendulum, exact period
      projectile.py         no drag, linear drag, quadratic drag
    waves/                  planned
    diffusion/              planned
  notebooks/                planned
  figures/                  generated PNG files and results.json
  tests/
  make_figures.py
```

## Relation to process-simulator

[process-simulator](https://github.com/Adam-Xsi/process-simulator) models semiconductor etching and deposition with Arrhenius-type rate equations. This repository studies the numerical side of modeling on simpler systems: how the choice of integrator and step size controls the error, and how to check a simulation against a known solution. The same checks apply to process models that have no closed-form solution.

## References

The structure and the checks were informed by these educational repositories:

- [patrickwalls/mathematicalpython](https://github.com/patrickwalls/mathematicalpython): experimental measurement of the order of accuracy from the slope of a log-log error plot.
- [barbagroup/CFDPython](https://github.com/barbagroup/CFDPython): building simulations step by step and analyzing accuracy and convergence.
- [AllenDowney/ModSimPy](https://github.com/AllenDowney/ModSimPy): physical modeling in Python, including projectile motion with drag, with tests run in CI.

## License

[MIT](LICENSE)
