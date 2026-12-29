import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from physics_playground.integrators import (  # noqa: E402
    INTEGRATORS,
    convergence_order,
    euler,
    integrate,
    rk4,
    semi_implicit_euler,
)
from physics_playground.mechanics import pendulum as pend  # noqa: E402
from physics_playground.mechanics import projectile as proj  # noqa: E402

CONV_DTS = [0.1, 0.05, 0.025, 0.0125, 0.00625, 0.003125]


def oscillator_errors(method):
    errs = []
    for dt in CONV_DTS:
        ts, ys = integrate(method, pend.harmonic_rhs(), [1.0, 0.0], 0.0, 10.0, dt)
        errs.append(np.max(np.linalg.norm(ys - pend.harmonic_exact(ts), axis=1)))
    return errs


@pytest.mark.parametrize("method", list(INTEGRATORS))
def test_last_sample_lands_on_t_end(method):
    ts, ys = integrate(method, pend.harmonic_rhs(), [1.0, 0.0], 0.0, 1.0, 0.3)
    assert ts[-1] == pytest.approx(1.0)
    assert len(ts) == len(ys)


def test_invalid_step_raises():
    with pytest.raises(ValueError):
        rk4(pend.harmonic_rhs(), [1.0, 0.0], 0.0, 1.0, 0.0)
    with pytest.raises(ValueError):
        integrate("leapfrog", pend.harmonic_rhs(), [1.0, 0.0], 0.0, 1.0, 0.1)


def test_semi_implicit_requires_even_state():
    with pytest.raises(ValueError):
        semi_implicit_euler(lambda t, y: -y, [1.0], 0.0, 1.0, 0.1)


@pytest.mark.parametrize(
    "method, low, high",
    [("euler", 0.9, 1.2), ("semi_implicit_euler", 0.9, 1.2), ("rk4", 3.8, 4.2)],
)
def test_convergence_order_harmonic_oscillator(method, low, high):
    order = convergence_order(CONV_DTS, oscillator_errors(method))
    assert low < order < high


def test_rk4_more_accurate_than_euler():
    assert oscillator_errors("rk4")[0] < 1e-3 * oscillator_errors("euler")[0]


def test_euler_energy_grows_and_symplectic_energy_stays_bounded():
    drifts = {}
    for m in INTEGRATORS:
        _, ys = integrate(m, pend.harmonic_rhs(), [1.0, 0.0], 0.0, 200.0, 0.05)
        e = pend.harmonic_energy(ys)
        drifts[m] = np.max(np.abs(e - e[0])) / e[0]
    assert drifts["euler"] > 100
    assert drifts["semi_implicit_euler"] < 0.05
    assert drifts["rk4"] < 1e-5


def test_elliptic_k_known_value():
    # K(0) = pi / 2
    assert pend.elliptic_k(0.0) == pytest.approx(math.pi / 2)
    # K(1/sqrt(2)) = Gamma(1/4)**2 / (4 sqrt(pi)); Gamma(1/4) = 3.6256099082219083
    expected = 3.6256099082219083**2 / (4 * math.sqrt(math.pi))
    assert pend.elliptic_k(1 / math.sqrt(2)) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("deg", [5, 30, 90, 150])
def test_pendulum_period_matches_elliptic_integral(deg):
    th0 = math.radians(deg)
    ts, ys = pend.simulate_pendulum(th0, 60.0, 0.001, "rk4")
    assert pend.measured_period(ts, ys[:, 0]) == pytest.approx(pend.pendulum_period(th0), rel=1e-8)


def test_small_amplitude_pendulum_follows_small_angle_solution():
    th0 = math.radians(1.0)
    ts, ys = pend.simulate_pendulum(th0, 20.0, 0.001, "rk4")
    assert np.max(np.abs(ys[:, 0] - pend.small_angle_solution(ts, th0))) < 1e-4


def test_large_amplitude_pendulum_departs_from_small_angle_solution():
    th0 = math.radians(90.0)
    ts, ys = pend.simulate_pendulum(th0, 20.0, 0.001, "rk4")
    assert np.max(np.abs(ys[:, 0] - pend.small_angle_solution(ts, th0))) > 1.0
    assert pend.pendulum_period(th0) > 1.1 * pend.pendulum_period(0.0)


def test_pendulum_energy_conserved_by_rk4():
    ts, ys = pend.simulate_pendulum(math.radians(120.0), 50.0, 0.01, "rk4")
    e = pend.pendulum_energy(ys)
    assert np.max(np.abs(e - e[0])) / e[0] < 1e-7


def test_projectile_without_drag_matches_analytic_solution():
    ts, ys = proj.simulate_projectile(50.0, 45.0, 7.0, 0.01)
    ex = proj.no_drag_analytic(ts, 50.0, 45.0)
    assert np.max(np.abs(ys[:, :2] - ex)) < 1e-9
    _, r = proj.landing(*proj.simulate_projectile(50.0, 45.0, 8.0, 0.001))
    assert r == pytest.approx(proj.no_drag_range(50.0, 45.0), rel=1e-8)


def test_projectile_with_linear_drag_matches_its_analytic_solution():
    ts, ys = proj.simulate_projectile(50.0, 45.0, 6.0, 0.001, "linear", 0.1)
    ex = proj.linear_drag_analytic(ts, 50.0, 45.0, 0.1)
    assert np.max(np.abs(ys[:, :2] - ex)) < 1e-9


@pytest.mark.parametrize("drag, k", [("linear", 0.1), ("quadratic", 0.01)])
def test_drag_shortens_range(drag, k):
    _, r = proj.landing(*proj.simulate_projectile(50.0, 45.0, 30.0, 0.001, drag, k))
    assert r < proj.no_drag_range(50.0, 45.0)
    _, r_strong = proj.landing(*proj.simulate_projectile(50.0, 45.0, 30.0, 0.001, drag, 2 * k))
    assert r_strong < r


def test_unknown_drag_model_raises():
    with pytest.raises(ValueError):
        proj.projectile_rhs("cubic", 0.1)


def test_euler_one_step_on_exponential_decay():
    # y' = -y, y(0) = 1: one Euler step gives 1 - dt.
    _, ys = euler(lambda t, y: -y, [1.0], 0.0, 0.1, 0.1)
    assert ys[-1, 0] == pytest.approx(0.9)
