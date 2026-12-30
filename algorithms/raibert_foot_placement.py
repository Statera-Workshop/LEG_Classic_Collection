"""Raibert foot placement: speed control of a trotting or hopping robot."""
import numpy as np

from bench import lipm
from classic_kit import G, outcome, rms

INFO = dict(
    type="algorithm", family="gait and footstep",
    name="Raibert foot placement", paper="Raibert, Legged Robots That Balance, 1986", function="control.reference_tracking",
    nodes=["E14"], inputs="body velocity, wanted velocity, stance time, hip position", outputs="landing point of the foot",
    origin="new", limits="heuristic for moderate speed; tune the gain k on the robot; the stance is modelled as a linear inverted pendulum")


def foot_target(hip, v, v_ref, stance, height, k=None):
    """Neutral point plus a velocity correction. For a short stance the neutral point is half the stance path, v T / 2."""
    w = np.sqrt(G / height)
    k = 0.3 / w if k is None else k
    return hip + v * np.tanh(w * stance / 2) / w + k * (v - v_ref)


def trot(v_cmd, pushes, feedback, stance=0.25, height=0.3):
    """One virtual foot per stance. Returns the RMS error of the velocity at touchdown."""
    x, v, err = np.zeros(2), np.zeros(2), []
    for c, push in zip(v_cmd, pushes):
        foot = foot_target(x, v, c, stance, height, None if feedback else 0.0)
        err.append(np.linalg.norm(v - c))
        x, v = lipm(x, v, foot, stance, height)
        v = v + push
        if np.linalg.norm(v) > 10:
            return 10.0
    return rms(err)


def check(seed, n=50, steps=80):
    rng, a, b = np.random.default_rng(seed), [], []
    for _ in range(n):
        cmd = np.repeat(rng.uniform([-0.5, -0.3], [1.0, 0.3], (steps // 20, 2)), 20, 0)
        push = rng.normal(0, 0.03, (steps, 2)) + (rng.random((steps, 1)) < 0.05) * rng.uniform(-0.5, 0.5, (steps, 2))
        a.append(trot(cmd, push, True)), b.append(trot(cmd, push, False))
    return outcome("RMS velocity error (m/s)", np.mean(a), np.mean(b), ok=max(a) < 0.5,
                   notes=f"{n} trots of {steps} steps with speed changes and pushes; reference: neutral point without correction")
