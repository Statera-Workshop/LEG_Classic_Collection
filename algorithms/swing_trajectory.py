"""Swing-foot trajectory: Bezier curve with clearance and a soft touchdown."""
from math import comb

import numpy as np

from classic_kit import outcome

INFO = dict(
    type="algorithm", family="gait and footstep",
    name="Bezier swing trajectory", paper="Hyun et al., High speed trot-running: implementation of a hierarchical controller, IJRR 2014",
    function="planning.path_motion_planning", nodes=["E14"], inputs="lift-off point, landing point, step height, swing time",
    outputs="foot position and velocity", origin="new", limits="fixed curve shape; obstacles only through the step height")


class SwingTrajectory:
    """Repeated end points give zero velocity and acceleration at lift-off and touchdown."""

    def __init__(self, start, end, height, T):
        a, b = np.asarray(start, float), np.asarray(end, float)
        s = np.array([0, 0, 0, 0.0, 0.5, 1.0, 1, 1, 1])
        self.P, self.T = a + s[:, None] * (b - a), T
        top = max(a[2], b[2]) + height
        z = np.array([a[2]] * 3 + [top] * 3 + [b[2]] * 3)
        peak = self._bezier(z[:, None], np.linspace(0, 1, 201)).max()
        base = max(a[2], b[2])
        z[3:6] = base + (top - base) * height / max(peak - base, 1e-9)            # so that the curve reaches the height
        self.P[:, 2] = z

    @staticmethod
    def _bezier(P, s):
        n, s = len(P) - 1, np.asarray(s, float)[:, None]
        return sum(comb(n, i) * (1 - s) ** (n - i) * s ** i * P[i] for i in range(n + 1))

    def position(self, t):
        return self._bezier(self.P, np.clip(np.atleast_1d(t) / self.T, 0, 1))

    def velocity(self, t):
        D = (len(self.P) - 1) * np.diff(self.P, axis=0) / self.T
        return self._bezier(D, np.clip(np.atleast_1d(t) / self.T, 0, 1))


def check(seed, n=200, delay=0.01):
    """Vertical speed of the foot when the ground is met 1 cm early."""
    rng, v, ref, low, ends = np.random.default_rng(seed), [], [], np.inf, 0.0
    for _ in range(n):
        a, b = np.r_[0, 0, 0], np.r_[rng.uniform(0.05, 0.35), rng.uniform(-0.1, 0.1), rng.uniform(-0.05, 0.05)]
        h, T, t = rng.uniform(0.05, 0.12), rng.uniform(0.2, 0.35), None
        s, t = SwingTrajectory(a, b, h, T), np.linspace(0, T, 2001)
        p = s.position(t)
        k = np.nonzero(p[:, 2] > b[2] + delay)[0][-1]
        v.append(abs(s.velocity(t[k])[0, 2]))
        z0, zt = max(a[2], b[2]) + h, b[2]                    # half sine from the highest point down to the landing point
        q = np.arccos(delay / (z0 - zt)) * 2 / np.pi
        ref.append((z0 - zt) * np.pi / T * np.sin(q * np.pi / 2))
        low = min(low, p[:, 2].max() - max(a[2], b[2]) - h)
        ends = max(ends, np.abs(s.velocity([0, T])).max(), np.abs(p[[0, -1]] - [a, b]).max())
    return outcome("vertical speed at 1 cm above the ground (m/s)", np.mean(v), np.mean(ref), ok=abs(low) < 2e-3 and ends < 1e-9,
                   notes=f"{n} steps up and down, step height reached, zero speed at both ends; reference: half-sine foot path")
