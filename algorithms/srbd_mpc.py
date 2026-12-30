"""Convex model predictive control of a trotting quadruped with a single rigid body model."""
import numpy as np

from classic_kit import G, outcome, rms, rot2, skew, so3_exp, solve_qp
from raibert_foot_placement import foot_target

INFO = dict(
    type="algorithm", family="predictive control",
    name="Convex MPC (single rigid body)", paper="Di Carlo et al., Dynamic locomotion in the MIT Cheetah 3 through convex MPC, IROS 2018",
    function="control.reference_tracking", nodes=["E14"], inputs="body state, foot positions, contact schedule, wanted velocity",
    outputs="ground reaction force of every foot", origin="new", limits="massless legs, small roll and pitch, flat ground; the QP solver is a small teaching version")

MASS, INERTIA = 12.0, np.diag([0.08, 0.25, 0.28])
HIPS = np.array([[0.19, 0.13, 0], [0.19, -0.13, 0], [-0.19, 0.13, 0], [-0.19, -0.13, 0]])
HEIGHT, DT, STANCE, MU, FMAX = 0.28, 0.03, 5, 0.5, 150.0      # stance length in MPC steps


def contact(k):
    """Trot: diagonal pairs change every STANCE steps."""
    return np.array([1, 0, 0, 1]) if (k // STANCE) % 2 == 0 else np.array([0, 1, 1, 0])


class ConvexMPC:
    """State: roll-pitch-yaw, position, angular velocity, velocity, gravity."""

    def __init__(self, N=10, Q=(60, 60, 20, 10, 10, 120, 0.3, 0.3, 0.5, 1, 1, 1, 0), r=2e-5):
        self.N, self.Q, self.r = N, np.array(Q, float), r

    def forces(self, x, feet, k, v_ref, yaw_rate):
        """x: 13 states. feet: 4 x 3 world positions. Returns 4 x 3 forces for the current step."""
        N, yaw = self.N, x[2]
        Rz = np.eye(3)
        Rz[:2, :2] = rot2(yaw)
        A = np.eye(13)
        A[:3, 6:9], A[3:6, 9:12], A[11, 12] = Rz.T * DT, np.eye(3) * DT, -DT
        Iw = np.linalg.inv(Rz @ INERTIA @ Rz.T)
        ref, B = np.zeros((N, 13)), []
        for i in range(N):
            t = (i + 1) * DT
            vw = Rz @ np.r_[v_ref, 0]
            ref[i] = np.r_[0, 0, yaw + yaw_rate * t, x[3:5] + vw[:2] * t, HEIGHT, 0, 0, yaw_rate, vw, G]
            b = np.zeros((13, 12))
            for j in range(4):
                p = feet[j] - x[3:6] if contact(k + i)[j] and contact(k)[j] else Rz @ HIPS[j] - [0, 0, HEIGHT]
                b[6:9, 3 * j:3 * j + 3], b[9:12, 3 * j:3 * j + 3] = Iw @ skew(p) * DT, np.eye(3) * DT / MASS
            B.append(b)
        S, g, row, free = np.zeros((13 * N, 12 * N)), np.empty(13 * N), np.zeros((13, 12 * N)), x
        for i in range(N):                                    # condensed prediction X = S U + g
            row, free = A @ row, A @ free
            row[:, 12 * i:12 * i + 12] += B[i]
            S[13 * i:13 * i + 13], g[13 * i:13 * i + 13] = row, free
        W = np.tile(self.Q, N)
        on = np.concatenate([np.repeat(contact(k + i), 3) for i in range(N)]).astype(bool)
        S = S[:, on]                                          # forces of swing legs are removed
        n = on.sum() // 3
        cone = np.array([[1, 0, MU], [-1, 0, MU], [0, 1, MU], [0, -1, MU], [0, 0, 1.0]])
        C, hi = np.kron(np.eye(n), cone), np.tile([2 * MU * FMAX] * 4 + [FMAX], n)
        s = 50.0                                              # force scale for the solver
        U = s * solve_qp(s * s * (S.T * W @ S + self.r * np.eye(3 * n)), s * S.T @ (W * (g - ref.ravel())), C, 0 * hi, hi / s,
                         iters=150, rho=0.5)
        F, a = np.zeros((4, 3)), np.nonzero(contact(k))[0]
        F[a] = U[:6].reshape(2, 3)
        F[:, 2] = np.clip(F[:, 2], 0, FMAX)
        F[:, :2] = np.clip(F[:, :2], -MU * F[:, 2:], MU * F[:, 2:])
        return F


def run(controller, v_ref, yaw_rate, push, steps=120, sub=15):
    """Rigid body simulation with full rotation. Returns velocity RMS error, or None after a fall."""
    p, v, R, w = np.r_[0, 0, HEIGHT], np.zeros(3), np.eye(3), np.zeros(3)
    feet, err, dt = HIPS * [1, 1, 0], [], DT / sub
    for k in range(steps):
        yaw = np.arctan2(R[1, 0], R[0, 0])
        rpy = np.array([np.arctan2(R[2, 1], R[2, 2]), -np.arcsin(np.clip(R[2, 0], -1, 1)), yaw])
        vw = rot2(yaw) @ v_ref
        if k % STANCE == 0:
            for j in np.nonzero(contact(k))[0]:               # new stance feet
                feet[j, :2] = foot_target((p + R @ HIPS[j])[:2], v[:2], vw, STANCE * DT, HEIGHT, 0.03)
        F = controller(np.r_[rpy, p, w, v, G], feet, k)
        if k == steps // 2:
            v = v + push
        for _ in range(sub):
            tau = sum(np.cross(feet[j] - p, F[j]) for j in range(4))
            Iw = R @ INERTIA @ R.T
            w = w + np.linalg.solve(Iw, tau - np.cross(w, Iw @ w)) * dt
            v = v + (F.sum(0) / MASS - [0, 0, G]) * dt
            p, R = p + v * dt, so3_exp(w * dt) @ R
        if R[2, 2] < 0.7 or not 0.12 < p[2] < 0.5:
            return None
        if k > 30:
            err.append(np.linalg.norm(v[:2] - vw))
    return rms(err)


def virtual_model(x, feet, k, v_ref):
    """Reference: PD forces on the body, shared equally by the two stance feet, without a prediction."""
    vw = rot2(x[2]) @ v_ref
    f = MASS * np.r_[4 * (vw - x[9:11]), G + 80 * (HEIGHT - x[5]) - 12 * x[11]] / 2
    return contact(k)[:, None] * np.r_[np.clip(f[:2], -MU * f[2], MU * f[2]), f[2]]


def check(seed, n=6):
    rng, mpc, a, b, e = np.random.default_rng(seed), ConvexMPC(), 0, 0, []
    for _ in range(n):
        v, yaw = rng.uniform([-0.3, -0.2], [0.8, 0.2]), rng.uniform(-0.5, 0.5)
        push = np.r_[rng.uniform(-0.4, 0.4, 2), 0]
        r = run(lambda x, f, k: mpc.forces(x, f, k, v, yaw), v, yaw, push)
        a, b = a + (r is not None), b + (run(lambda x, f, k: virtual_model(x, f, k, v), v, yaw, push) is not None)
        e += [r] if r is not None else []
    return outcome("trots without a fall", a / n, b / n, "higher", ok=bool(e) and np.mean(e) < 0.3,
                   notes=f"{n} simulated trots of 3.6 s with a push, velocity RMS error {np.mean(e) if e else np.nan:.2f} m/s; reference: PD body "
                         "forces shared equally by the stance feet")
