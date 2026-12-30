"""ZMP preview control: centre-of-mass motion that follows planned foot steps."""
import numpy as np
from scipy.linalg import solve_discrete_are

from classic_kit import G, outcome, rms

INFO = dict(
    type="algorithm", family="balance and whole body",
    name="ZMP preview control", paper="Kajita et al., Biped walking pattern generation by using preview control of zero-moment point, ICRA 2003",
    function="control.reference_tracking", nodes=["E14"], inputs="zero-moment-point reference for the next 1.6 s",
    outputs="centre-of-mass position, velocity, acceleration", origin="CTRL_Classic_ZMPPreview",
    limits="constant height of the centre of mass, flat ground, no angular momentum")


class ZmpPreview:
    def __init__(self, dt=0.01, height=0.8, preview=160, r=1e-6):
        self.A = np.array([[1, dt, dt ** 2 / 2], [0, 1, dt], [0, 0, 1]])
        self.B = np.array([[dt ** 3 / 6], [dt ** 2 / 2], [dt]])
        self.C, self.n = np.array([[1, 0, -height / G]]), preview
        Bt, It = np.r_[self.C @ self.B, self.B], np.eye(4, 1)
        Ft = np.r_[self.C @ self.A, self.A]
        At, Q, R = np.c_[It, Ft], np.diag([1.0, 0, 0, 0]), np.array([[r]])
        P = solve_discrete_are(At, Bt, Q, R)
        K = np.linalg.inv(R + Bt.T @ P @ Bt)
        self.Gi, self.Gx = float((K @ Bt.T @ P @ It)[0, 0]), K @ Bt.T @ P @ Ft
        Ac = At - Bt @ K @ Bt.T @ P @ At
        X, self.Gd = -Ac.T @ P @ It, np.zeros(preview)
        self.Gd[0] = -self.Gi
        for k in range(1, preview):
            self.Gd[k] = float((K @ Bt.T @ X)[0, 0])
            X = Ac.T @ X

    def track(self, ref, preview=True):
        """ref ends with n preview samples. Returns the zero-moment point and the centre of mass."""
        N = len(ref) - self.n
        x, e, zmp, com = np.array([[ref[0]], [0.0], [0.0]]), 0.0, np.empty(N), np.empty(N)
        for k in range(N):
            y = float((self.C @ x)[0, 0])
            e += y - ref[k]
            ahead = float(self.Gd @ ref[k + 1:k + 1 + self.n]) if preview else self.Gd.sum() * ref[k]
            x = self.A @ x + self.B * (-self.Gi * e - float((self.Gx @ x)[0, 0]) - ahead)
            zmp[k], com[k] = y, x[0, 0]
        return zmp, com


def check(seed, walks=20):
    rng, c, e, last = np.random.default_rng(seed), ZmpPreview(), {True: [], False: []}, []
    for _ in range(walks):
        lx, ly = rng.uniform(0.2, 0.35, 10), rng.uniform(0.08, 0.12)
        for f in (np.r_[0, 0, np.cumsum(lx), np.sum(lx)], np.r_[0, ly * (-1.0) ** np.arange(11), 0]):
            ref = np.r_[np.repeat(f, 80), np.full(c.n + 200, f[-1])]
            for p in e:
                z, com = c.track(ref, p)
                e[p].append(rms(z - ref[:len(z)]))
                if p:
                    last.append(abs(com[-1] - f[-1]))
    return outcome("ZMP RMS error (m)", np.mean(e[True]), np.mean(e[False]), ok=max(last) < 0.02,
                   notes=f"{walks} walks of 10 steps, forward and sideways; reference: the same servo without preview")
