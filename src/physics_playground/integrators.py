"""Fixed-step integrators for first-order systems dy/dt = f(t, y).

Every integrator works on any state vector. ``semi_implicit_euler`` additionally
assumes that the state is laid out as ``[positions..., velocities...]`` with the
two halves of equal length, which is how the mechanics models in this package
store their state.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

Derivative = Callable[[float, np.ndarray], np.ndarray]


def _steps(t0: float, t1: float, dt: float) -> tuple[int, float]:
    """Number of steps and the adjusted step size so that the last step lands on t1."""
    if dt <= 0:
        raise ValueError("dt must be positive")
    if t1 < t0:
        raise ValueError("t1 must not be smaller than t0")
    n = max(1, int(round((t1 - t0) / dt))) if t1 > t0 else 0
    return n, ((t1 - t0) / n if n else dt)


def _allocate(y0, n):
    y0 = np.asarray(y0, dtype=float)
    ys = np.empty((n + 1, y0.size))
    ys[0] = y0
    return y0, ys


def euler(f: Derivative, y0, t0: float, t1: float, dt: float):
    """Explicit (forward) Euler: y[n+1] = y[n] + dt * f(t[n], y[n]). First order."""
    n, h = _steps(t0, t1, dt)
    y0, ys = _allocate(y0, n)
    ts = t0 + h * np.arange(n + 1)
    for i in range(n):
        ys[i + 1] = ys[i] + h * np.asarray(f(ts[i], ys[i]), dtype=float)
    return ts, ys


def semi_implicit_euler(f: Derivative, y0, t0: float, t1: float, dt: float):
    """Semi-implicit (symplectic) Euler for state = [q, v]. First order.

    The velocity is advanced first, then the position is advanced with the new
    velocity: v[n+1] = v[n] + dt * a(t[n], q[n], v[n]), q[n+1] = q[n] + dt * v[n+1].
    """
    n, h = _steps(t0, t1, dt)
    y0, ys = _allocate(y0, n)
    if y0.size % 2:
        raise ValueError("semi_implicit_euler needs state = [positions..., velocities...]")
    half = y0.size // 2
    ts = t0 + h * np.arange(n + 1)
    for i in range(n):
        d = np.asarray(f(ts[i], ys[i]), dtype=float)
        v_new = ys[i, half:] + h * d[half:]
        q_new = ys[i, :half] + h * v_new
        ys[i + 1, :half] = q_new
        ys[i + 1, half:] = v_new
    return ts, ys


def rk4(f: Derivative, y0, t0: float, t1: float, dt: float):
    """Classic fourth-order Runge-Kutta. Fourth order."""
    n, h = _steps(t0, t1, dt)
    y0, ys = _allocate(y0, n)
    ts = t0 + h * np.arange(n + 1)
    for i in range(n):
        t, y = ts[i], ys[i]
        k1 = np.asarray(f(t, y), dtype=float)
        k2 = np.asarray(f(t + h / 2, y + h / 2 * k1), dtype=float)
        k3 = np.asarray(f(t + h / 2, y + h / 2 * k2), dtype=float)
        k4 = np.asarray(f(t + h, y + h * k3), dtype=float)
        ys[i + 1] = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return ts, ys


INTEGRATORS: dict[str, Callable] = {
    "euler": euler,
    "semi_implicit_euler": semi_implicit_euler,
    "rk4": rk4,
}


def integrate(method: str, f: Derivative, y0, t0: float, t1: float, dt: float):
    """Run one of the integrators by name (a key of ``INTEGRATORS``)."""
    try:
        step = INTEGRATORS[method]
    except KeyError:
        raise ValueError(f"unknown method {method!r}; choose from {sorted(INTEGRATORS)}") from None
    return step(f, y0, t0, t1, dt)


def convergence_order(dts, errors) -> float:
    """Estimate the order p from error ~ C * dt**p by a straight-line fit in log-log scale."""
    dts = np.asarray(dts, dtype=float)
    errors = np.asarray(errors, dtype=float)
    slope, _ = np.polyfit(np.log(dts), np.log(errors), 1)
    return float(slope)
