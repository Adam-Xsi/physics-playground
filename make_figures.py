"""Generate the figures in figures/ and the measured numbers in figures/results.json.

Run from the repository root:

    python make_figures.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from physics_playground.integrators import INTEGRATORS, convergence_order, integrate  # noqa: E402
from physics_playground.mechanics import pendulum as pend  # noqa: E402
from physics_playground.mechanics import projectile as proj  # noqa: E402

FIG = ROOT / "figures"

LABELS = {
    "euler": "Euler",
    "semi_implicit_euler": "Semi-implicit Euler",
    "rk4": "RK4",
}
COLORS = {
    "euler": "#c0392b",
    "semi_implicit_euler": "#e08e0b",
    "rk4": "#1f5fa8",
}
MARKERS = {"euler": "o", "semi_implicit_euler": "s", "rk4": "^"}

# Convergence study settings.
CONV_T = 10.0
CONV_DTS = [0.1, 0.05, 0.025, 0.0125, 0.00625, 0.003125]

# Energy study settings: harmonic oscillator, omega = 1, 200 time units (about 31.8 periods).
ENERGY_T = 200.0
ENERGY_DT = 0.05

# Projectile settings.
V0 = 50.0  # m/s
ANGLE = 45.0  # degrees
B_LINEAR = 0.1  # kg/s, linear drag coefficient
C_QUAD = 0.01  # kg/m, quadratic drag coefficient

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 120,
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def convergence_study():
    out = {}
    for m in INTEGRATORS:
        dts, errs = [], []
        for dt in CONV_DTS:
            ts, ys = integrate(m, pend.harmonic_rhs(), [1.0, 0.0], 0.0, CONV_T, dt)
            err = np.max(np.linalg.norm(ys - pend.harmonic_exact(ts), axis=1))
            dts.append(float(ts[1] - ts[0]))
            errs.append(float(err))
        out[m] = {"dt": dts, "max_error": errs, "order": convergence_order(dts, errs)}
    return out


def plot_convergence(conv):
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for m, d in conv.items():
        ax.loglog(d["dt"], d["max_error"], marker=MARKERS[m], color=COLORS[m],
                  label=f"{LABELS[m]}: measured order {d['order']:.2f}")
    dts = np.array(CONV_DTS)
    ref1 = conv["semi_implicit_euler"]["max_error"][-1] * (dts / dts[-1])
    ref4 = conv["rk4"]["max_error"][0] * (dts / dts[0]) ** 4
    ax.loglog(dts, ref1, "k--", lw=0.8, label="slope 1")
    ax.loglog(dts, ref4, "k:", lw=1.0, label="slope 4")
    ax.set_xlabel("time step dt")
    ax.set_ylabel("max error over 0 <= t <= 10")
    ax.set_title("Harmonic oscillator: global error vs step size")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "convergence_order.png")
    plt.close(fig)


def energy_study():
    out = {}
    series = {}
    for m in INTEGRATORS:
        ts, ys = integrate(m, pend.harmonic_rhs(), [1.0, 0.0], 0.0, ENERGY_T, ENERGY_DT)
        e = pend.harmonic_energy(ys)
        rel = (e - e[0]) / e[0]
        series[m] = (ts, rel)
        out[m] = {
            "max_abs_relative_drift": float(np.max(np.abs(rel))),
            "final_relative_drift": float(rel[-1]),
        }
    return out, series


def plot_energy(series):
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for m, (ts, rel) in series.items():
        ax.plot(ts, rel, color=COLORS[m], lw=1.0, label=LABELS[m])
    ax.set_yscale("symlog", linthresh=1e-8)
    ax.set_xlabel("time")
    ax.set_ylabel("(E(t) - E(0)) / E(0)")
    ax.set_title(f"Harmonic oscillator: energy drift, dt = {ENERGY_DT}")
    ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "energy_drift.png")
    plt.close(fig)


def pendulum_study():
    out = {"amplitudes_deg": [], "period_exact": [], "period_measured_rk4": [],
           "period_small_angle": [], "max_deviation_from_small_angle": []}
    t0 = 2 * math.pi * math.sqrt(1 / 9.81)
    for deg in [1, 5, 10, 20, 30, 45, 60, 90, 120, 150]:
        th0 = math.radians(deg)
        ts, ys = pend.simulate_pendulum(th0, 60.0, 0.001, "rk4")
        out["amplitudes_deg"].append(deg)
        out["period_exact"].append(pend.pendulum_period(th0))
        out["period_measured_rk4"].append(pend.measured_period(ts, ys[:, 0]))
        out["period_small_angle"].append(t0)
        ts2, ys2 = pend.simulate_pendulum(th0, 20.0, 0.001, "rk4")
        dev = np.max(np.abs(ys2[:, 0] - pend.small_angle_solution(ts2, th0)))
        out["max_deviation_from_small_angle"].append(float(dev))
    exact = np.array(out["period_exact"])
    meas = np.array(out["period_measured_rk4"])
    out["max_relative_period_error_rk4"] = float(np.max(np.abs(meas - exact) / exact))
    return out


def plot_pendulum(study):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.2))
    t_fine = np.linspace(0, 20, 2000)
    for deg, color in [(10, "#1f5fa8"), (45, "#2e8b57"), (90, "#c0392b")]:
        th0 = math.radians(deg)
        ts, ys = pend.simulate_pendulum(th0, 20.0, 0.001, "rk4")
        ax1.plot(ts, np.degrees(ys[:, 0]), color=color, label=f"nonlinear, {deg} deg")
        ax1.plot(t_fine, np.degrees(pend.small_angle_solution(t_fine, th0)), color=color,
                 ls="--", lw=0.9, label=f"small-angle, {deg} deg")
    ax1.set_xlabel("time (s)")
    ax1.set_ylabel("angle (deg)")
    ax1.set_title("Pendulum vs small-angle solution")
    ax1.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)

    amps = np.linspace(0.5, 170, 200)
    t0 = 2 * math.pi * math.sqrt(1 / 9.81)
    ax2.plot(amps, [pend.pendulum_period(math.radians(a)) / t0 for a in amps], color="#1f5fa8",
             label="exact T / T0 (elliptic integral)")
    a_deg = np.array(study["amplitudes_deg"])
    ax2.plot(a_deg, np.array(study["period_measured_rk4"]) / t0, "o", ms=4, color="#c0392b",
             label="RK4, zero crossings")
    ax2.axhline(1.0, color="k", ls="--", lw=0.8, label="small-angle T0")
    ax2.set_xlabel("release angle (deg)")
    ax2.set_ylabel("period / small-angle period")
    ax2.set_title("Period grows with amplitude")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "pendulum.png")
    plt.close(fig)


def projectile_study():
    r0 = proj.no_drag_range(V0, ANGLE)
    out = {"speed_m_s": V0, "angle_deg": ANGLE, "range_no_drag_analytic_m": r0}

    # No-drag check against the analytic solution, RK4.
    t_flight = 2 * V0 * math.sin(math.radians(ANGLE)) / 9.81
    ts, ys = proj.simulate_projectile(V0, ANGLE, t_flight, 0.01)
    ex = proj.no_drag_analytic(ts, V0, ANGLE)
    out["no_drag_rk4_max_position_error_m"] = float(np.max(np.linalg.norm(ys[:, :2] - ex, axis=1)))
    _, r_num = proj.landing(*proj.simulate_projectile(V0, ANGLE, t_flight + 1, 0.001))
    out["no_drag_rk4_range_m"] = r_num

    # Linear drag check against its own analytic solution.
    ts, ys = proj.simulate_projectile(V0, ANGLE, 20.0, 0.001, "linear", B_LINEAR)
    ex = proj.linear_drag_analytic(ts, V0, ANGLE, B_LINEAR)
    out["linear_drag_rk4_vs_linear_analytic_max_error_m"] = float(np.max(np.abs(ys[:, :2] - ex)))

    cases = {
        "linear": [("b_kg_s", b) for b in (0.05, 0.1, 0.25)],
        "quadratic": [("c_kg_m", c) for c in (0.005, 0.01, 0.02)],
    }
    for drag, coeffs in cases.items():
        rows = []
        for name, k in coeffs:
            _, r = proj.landing(*proj.simulate_projectile(V0, ANGLE, 30.0, 0.0005, drag, k))
            rows.append({name: k, "range_m": r, "range_over_no_drag": r / r0})
        out[f"{drag}_drag"] = rows
    out["b_linear_kg_s"] = B_LINEAR
    out["c_quadratic_kg_m"] = C_QUAD
    return out


def plot_projectile():
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    t_flight = 2 * V0 * math.sin(math.radians(ANGLE)) / 9.81
    t = np.linspace(0, t_flight, 300)
    ex = proj.no_drag_analytic(t, V0, ANGLE)
    ax.plot(ex[:, 0], ex[:, 1], "k--", lw=1.0, label="no drag, analytic")

    ts, ys = proj.simulate_projectile(V0, ANGLE, t_flight, 0.01)
    ax.plot(ys[::20, 0], ys[::20, 1], "o", ms=3, color="#555555", label="no drag, RK4")

    for drag, k, color, label in [
        ("linear", B_LINEAR, "#e08e0b", f"linear drag, b = {B_LINEAR} kg/s"),
        ("quadratic", C_QUAD, "#1f5fa8", f"quadratic drag, c = {C_QUAD} kg/m"),
    ]:
        ts, ys = proj.simulate_projectile(V0, ANGLE, 30.0, 0.001, drag, k)
        keep = ys[:, 1] >= 0
        last = np.nonzero(keep)[0][-1] + 2
        ax.plot(ys[:last, 0], np.maximum(ys[:last, 1], 0), color=color, label=label)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"Projectile launched at {V0:.0f} m/s and {ANGLE:.0f} deg")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "projectile_drag.png")
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    conv = convergence_study()
    plot_convergence(conv)
    energy, series = energy_study()
    plot_energy(series)
    pendulum = pendulum_study()
    plot_pendulum(pendulum)
    projectile = projectile_study()
    plot_projectile()

    results = {
        "convergence": {"t_end": CONV_T, "methods": conv},
        "energy": {"t_end": ENERGY_T, "dt": ENERGY_DT, "methods": energy},
        "pendulum": pendulum,
        "projectile": projectile,
    }
    (FIG / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    print("Convergence on the harmonic oscillator, 0 <= t <= 10")
    for m, d in conv.items():
        print(f"  {LABELS[m]:20s} order {d['order']:.3f}  "
              f"error at dt={d['dt'][0]}: {d['max_error'][0]:.3e}  "
              f"at dt={d['dt'][-1]}: {d['max_error'][-1]:.3e}")
    print(f"Energy drift, t_end={ENERGY_T}, dt={ENERGY_DT}")
    for m, d in energy.items():
        print(f"  {LABELS[m]:20s} max |dE/E0| {d['max_abs_relative_drift']:.3e}  "
              f"final dE/E0 {d['final_relative_drift']:.3e}")
    print("Pendulum")
    for i, deg in enumerate(pendulum["amplitudes_deg"]):
        print(f"  {deg:4d} deg  T exact {pendulum['period_exact'][i]:.6f}  "
              f"T RK4 {pendulum['period_measured_rk4'][i]:.6f}  "
              f"max |theta - small angle| {pendulum['max_deviation_from_small_angle'][i]:.3e} rad")
    print(f"  max relative period error {pendulum['max_relative_period_error_rk4']:.3e}")
    print("Projectile")
    print(json.dumps(projectile, indent=2))


if __name__ == "__main__":
    main()
