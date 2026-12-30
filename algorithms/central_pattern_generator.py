"""Central pattern generator: coupled Hopf oscillators that produce gait phases."""
import numpy as np

from classic_kit import outcome, rot2

INFO = dict(
    type="algorithm", family="gait and footstep",
    name="Central pattern generator", paper="Righetti & Ijspeert, Pattern generators with sensory feedback for the control of quadruped locomotion, ICRA 2008",
    function="control.reference_tracking", nodes=["E14"], inputs="gait (phase offset of each leg), frequency, amplitude",
    outputs="smooth hip and knee references for four legs", origin="new", limits="open loop: no balance and no foot contact feedback")

# leg order: front left, front right, rear left, rear right; share of one cycle
GAITS = dict(trot=[0, 0.5, 0.5, 0], walk=[0, 0.5, 0.75, 0.25], pace=[0, 0.5, 0, 0.5], bound=[0, 0, 0.5, 0.5])


class CPG:
    def __init__(self, gait, freq=2.0, amp=1.0, gain=10.0, coupling=8.0):
        self.w, self.mu, self.a, self.k, self.gait = 2 * np.pi * freq, amp ** 2, gain, coupling, gait
        self.set_gait(gait)

    def set_gait(self, gait):
        p = 2 * np.pi * np.array(GAITS[gait])
        self.R = [[rot2(p[i] - p[j]) for j in range(4)] for i in range(4)]

    def step(self, X, dt):
        """X: 4 x 2 oscillator states. Returns the next states."""
        r2 = (X ** 2).sum(1, keepdims=True)
        d = self.a * (self.mu - r2) * X + self.w * np.stack([-X[:, 1], X[:, 0]], 1)
        for i in range(4):
            d[i] += self.k * sum(self.R[i][j] @ X[j] - X[i] for j in range(4) if j != i) / 3
        return X + d * dt

    @staticmethod
    def joints(X, hip=0.35, knee=0.5, stand=(0.8, -1.6)):
        """Hip swings with x; the knee bends only during the swing half (y > 0)."""
        return np.stack([stand[0] + hip * X[:, 0], stand[1] - knee * np.maximum(X[:, 1], 0)], 1)


def phase_error(X, gait):
    """Mean circular difference to the wanted phase offsets (share of a cycle)."""
    z = np.exp(1j * (np.arctan2(X[:, 1], X[:, 0]) - 2 * np.pi * np.array(GAITS[gait])))
    return float(np.abs(np.angle(z / (z.mean() / abs(z.mean())))).mean() / (2 * np.pi))


def check(seed, n=6, dt=0.002):
    rng, e, ref = np.random.default_rng(seed), [], []
    for _ in range(n):
        for g in GAITS:
            X0, other = rng.normal(0, 1, (4, 2)), rng.choice([k for k in GAITS if k != g])
            for k, out in ((8.0, e), (0.0, ref)):
                c, X = CPG(other, coupling=k), X0
                for i in range(3000):                         # the gait changes after 3 s, 3 s to settle
                    if i == 1500:
                        c.set_gait(g)
                    X = c.step(X, dt) + rng.normal(0, 0.02 * np.sqrt(dt), (4, 2))   # leaves unstable gait patterns
                out.append(phase_error(X, g))
    return outcome("mean phase error (share of a cycle)", np.mean(e), np.mean(ref), ok=max(e) < 0.02,
                   notes=f"{len(e)} random starts with a gait change; reference: oscillators without coupling")
