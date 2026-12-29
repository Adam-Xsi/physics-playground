"""Projectile motion without drag, with linear drag and with quadratic drag.

State is [x, y, vx, vy]. Drag force is -b v (linear) or -c |v| v (quadratic).
"""

from __future__ import annotations

import math

import numpy as np

from ..integrators import integrate


def projectile_rhs(drag: str = "none", k: float = 0.0, g: float = 9.81, mass: float = 1.0):
    """Right-hand side. ``k`` is b for linear drag and c for quadratic drag."""
    if drag not in ("none", "linear", "quadratic"):
        raise ValueError("drag must be 'none', 'linear' or 'quadratic'")

    def f(t, s):
        vx, vy = s[2], s[3]
        if drag == "linear":
            ax, ay = -(k / mass) * vx, -g - (k / mass) * vy
        elif drag == "quadratic":
            speed = math.hypot(vx, vy)
            ax, ay = -(k / mass) * speed * vx, -g - (k / mass) * speed * vy
        else:
            ax, ay = 0.0, -g
        return np.array([vx, vy, ax, ay])

    return f


def launch_state(speed: float, angle_deg: float, x0: float = 0.0, y0: float = 0.0):
    a = math.radians(angle_deg)
    return np.array([x0, y0, speed * math.cos(a), speed * math.sin(a)])


def no_drag_analytic(t, speed: float, angle_deg: float, g: float = 9.81, y0: float = 0.0):
    """Vacuum trajectory: x = v0 cos(a) t, y = y0 + v0 sin(a) t - g t**2 / 2."""
    a = math.radians(angle_deg)
    t = np.asarray(t, dtype=float)
    x = speed * math.cos(a) * t
    y = y0 + speed * math.sin(a) * t - 0.5 * g * t**2
    return np.stack([x, y], axis=-1)


def no_drag_range(speed: float, angle_deg: float, g: float = 9.81) -> float:
    """Range on level ground: v0**2 sin(2a) / g."""
    return speed**2 * math.sin(2 * math.radians(angle_deg)) / g


def linear_drag_analytic(t, speed: float, angle_deg: float, b: float, g: float = 9.81, mass: float = 1.0):
    """Exact trajectory with linear drag, launched from the origin."""
    a = math.radians(angle_deg)
    tau = mass / b  # velocity relaxation time
    t = np.asarray(t, dtype=float)
    decay = 1 - np.exp(-t / tau)
    x = speed * math.cos(a) * tau * decay
    y = (speed * math.sin(a) + g * tau) * tau * decay - g * tau * t
    return np.stack([x, y], axis=-1)


def simulate_projectile(speed: float, angle_deg: float, t_end: float, dt: float, drag: str = "none",
                        k: float = 0.0, method: str = "rk4", g: float = 9.81, mass: float = 1.0):
    return integrate(method, projectile_rhs(drag, k, g, mass), launch_state(speed, angle_deg), 0.0, t_end, dt)


def landing(ts, ys):
    """Landing point on y = 0 by linear interpolation between the last two samples above ground.

    Returns (time, range). The trajectory must start above or on the ground and end below it.
    """
    y = ys[:, 1]
    below = np.nonzero(y < 0)[0]
    if below.size == 0 or below[0] == 0:
        raise ValueError("trajectory does not land within the simulated time")
    i = below[0]
    frac = y[i - 1] / (y[i - 1] - y[i])
    t_land = ts[i - 1] + frac * (ts[i] - ts[i - 1])
    x_land = ys[i - 1, 0] + frac * (ys[i, 0] - ys[i - 1, 0])
    return float(t_land), float(x_land)
