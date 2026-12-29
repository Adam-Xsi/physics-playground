"""Simple pendulum and the harmonic oscillator.

Pendulum: theta'' = -(g / L) sin(theta).
Small-angle approximation: theta'' = -(g / L) theta, with solution
theta(t) = theta0 cos(omega t) + (omega0 / omega) sin(omega t), omega = sqrt(g / L).
"""

from __future__ import annotations

import math

import numpy as np

from ..integrators import integrate


def harmonic_rhs(omega: float = 1.0):
    """Right-hand side of x'' = -omega**2 x, state [x, v]."""

    def f(t, y):
        return np.array([y[1], -(omega**2) * y[0]])

    return f


def harmonic_exact(t, x0: float = 1.0, v0: float = 0.0, omega: float = 1.0):
    t = np.asarray(t, dtype=float)
    x = x0 * np.cos(omega * t) + v0 / omega * np.sin(omega * t)
    v = -x0 * omega * np.sin(omega * t) + v0 * np.cos(omega * t)
    return np.stack([x, v], axis=-1)


def harmonic_energy(y, omega: float = 1.0):
    y = np.asarray(y, dtype=float)
    return 0.5 * y[..., 1] ** 2 + 0.5 * omega**2 * y[..., 0] ** 2


def pendulum_rhs(length: float = 1.0, g: float = 9.81):
    """Right-hand side of the nonlinear pendulum, state [theta, omega]."""

    def f(t, y):
        return np.array([y[1], -(g / length) * math.sin(y[0])])

    return f


def small_angle_solution(t, theta0: float, omega0: float = 0.0, length: float = 1.0, g: float = 9.81):
    """Analytic solution of the linearized pendulum."""
    w = math.sqrt(g / length)
    t = np.asarray(t, dtype=float)
    return theta0 * np.cos(w * t) + omega0 / w * np.sin(w * t)


def pendulum_energy(y, length: float = 1.0, g: float = 9.81, mass: float = 1.0):
    """Total energy with the zero of potential at the lowest point."""
    y = np.asarray(y, dtype=float)
    kinetic = 0.5 * mass * (length * y[..., 1]) ** 2
    potential = mass * g * length * (1 - np.cos(y[..., 0]))
    return kinetic + potential


def elliptic_k(k: float, tol: float = 1e-15) -> float:
    """Complete elliptic integral of the first kind, K(k), by the arithmetic-geometric mean.

    ``k`` is the elliptic modulus (not the parameter m = k**2).
    """
    if not 0 <= k < 1:
        raise ValueError("modulus k must be in [0, 1)")
    a, b = 1.0, math.sqrt(1 - k * k)
    while abs(a - b) > tol * a:
        a, b = 0.5 * (a + b), math.sqrt(a * b)
    return math.pi / (2 * a)


def pendulum_period(theta0: float, length: float = 1.0, g: float = 9.81) -> float:
    """Exact period of the nonlinear pendulum released from rest at angle theta0."""
    return 4 * math.sqrt(length / g) * elliptic_k(math.sin(abs(theta0) / 2))


def simulate_pendulum(theta0: float, t_end: float, dt: float, method: str = "rk4",
                      omega0: float = 0.0, length: float = 1.0, g: float = 9.81):
    return integrate(method, pendulum_rhs(length, g), [theta0, omega0], 0.0, t_end, dt)


def measured_period(ts, theta) -> float:
    """Period from upward zero crossings of theta, averaged over all full periods."""
    theta = np.asarray(theta)
    idx = np.nonzero((theta[:-1] < 0) & (theta[1:] >= 0))[0]
    if idx.size < 2:
        raise ValueError("need at least two upward zero crossings")
    # Linear interpolation of each crossing time.
    frac = -theta[idx] / (theta[idx + 1] - theta[idx])
    crossings = ts[idx] + frac * (ts[idx + 1] - ts[idx])
    return float((crossings[-1] - crossings[0]) / (crossings.size - 1))
