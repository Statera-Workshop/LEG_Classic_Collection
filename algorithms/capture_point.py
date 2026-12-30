"""Capture point stepping: where to put the foot so that a pushed robot comes to rest."""
import numpy as np

from bench import lipm
from classic_kit import G, outcome

INFO = dict(
    type="algorithm", family="gait and footstep",
    name="Capture point", paper="Pratt et al., Capture point: a step toward humanoid push recovery, Humanoids 2006",
    function="control.reference_tracking", nodes=["E14"], inputs="position and velocity of the centre of mass, leg length limit",
    outputs="next foot position", origin="new", limits="linear inverted pendulum, point feet, instantaneous steps on flat ground")


def capture_point(x, v, height):
    return x + v * np.sqrt(height / G)


def next_step(x, v, foot, t_left, height, max_step):
    """Foot target at touchdown in t_left seconds, limited to the reachable step length (2D)."""
    xt, vt = lipm(x, v, foot, t_left, height)
    d = capture_point(xt, vt, height) - xt
    r = np.linalg.norm(d)
    return xt + d * min(1.0, max_step / max(r, 1e-9))


def recover(x, v, stepping, height=0.9, T=0.35, max_step=0.6, steps=8):
    """The robot falls when the centre of mass gets further from the foot than the leg allows."""
    foot = np.zeros(2)
    for _ in range(steps):
        target = next_step(x, v, foot, T, height, max_step) if stepping else None
        x, v = lipm(x, v, foot, T, height)
        if np.linalg.norm(x - foot) > 0.7:
            return False
        foot = target if stepping else x.copy()               # reference: step in place below the body
    return np.linalg.norm(v) < 0.3


def check(seed, n=500):
    rng, a, b = np.random.default_rng(seed), 0, 0
    for _ in range(n):
        ang, s = rng.uniform(0, 2 * np.pi), rng.uniform(0.1, 1.0)
        x, v = rng.normal(0, 0.02, 2), s * np.array([np.cos(ang), np.sin(ang)])
        a, b = a + recover(x, v, True), b + recover(x, v, False)
    return outcome("pushes recovered", a / n, b / n, "higher",
                   notes=f"{n} pushes of 0.1-1.0 m/s in random directions, 0.35 s per step; reference: steps below the body")
