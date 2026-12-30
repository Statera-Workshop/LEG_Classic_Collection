"""Whole-body control as a quadratic program: body motion, contact forces and joint torques together."""
import numpy as np

from bench import PlanarBiped
from classic_kit import outcome, rms, solve_qp

INFO = dict(
    type="algorithm", family="balance and whole body",
    name="Whole-body QP", paper="Escande, Mansard & Wieber, Hierarchical quadratic programming, IJRR 2014",
    function="control.actuator_control", nodes=["E14", "E13"], inputs="robot state and model, wanted body motion, contact state",
    outputs="joint torques, contact forces", origin="new",
    limits="weighted tasks instead of a strict hierarchy; planar model with both feet on the ground; small teaching QP solver")


def whole_body_qp(model, q, qd, acc_ref, tau_max=80.0, f_min=5.0):
    """Variables: joint accelerations (7) and foot forces (4). Returns torques (4) and forces (2 x 2: x, z)."""
    M, b, J, Jd = model.dynamics(q, qd)
    n, m = model.n, 4
    task = np.zeros((3, n + m))
    task[:, :3] = np.eye(3)
    W = np.diag([50.0, 50.0, 20.0])
    P = 2 * task.T @ W @ task + np.diag(np.r_[np.full(n, 1e-3), np.full(m, 1e-4)])
    g = -2 * task.T @ W @ acc_ref
    dyn = np.c_[M, -J.T]                                      # M qdd + b - J' f = (0, tau)
    mu = model.mu
    cone = np.zeros((6, n + m))
    for k in range(2):
        x, z = n + 2 * k, n + 2 * k + 1
        cone[3 * k, [x, z]], cone[3 * k + 1, [x, z]], cone[3 * k + 2, z] = [1, mu], [-1, mu], 1
    A = np.vstack([dyn[:3], np.c_[J, np.zeros((m, m))], cone, dyn[3:]])
    lo = np.r_[-b[:3], -Jd, np.tile([0, 0, f_min], 2), -tau_max - b[3:]]
    hi = np.r_[-b[:3], -Jd, np.full(6, 1e4), tau_max - b[3:]]
    s = np.r_[np.ones(n), np.full(m, 50.0)]                   # variable scaling for the solver
    k = 1 / np.linalg.norm(A * s, axis=1)
    x = s * solve_qp(P * np.outer(s, s), g * s, A * s * k[:, None], lo * k, hi * k, iters=400, rho=10.0)
    return dyn[3:] @ x + b[3:], x[n:].reshape(2, 2)


def stand_pose(model, body, feet):
    """Joint angles for a body pose and two foot positions (knees bend backwards)."""
    q = np.r_[body, np.zeros(4)]
    for k, h in enumerate(model.hips):
        hip = body[:2] + h * np.array([np.cos(body[2]), -np.sin(body[2])])
        d = feet[k] - hip
        r = min(np.linalg.norm(d), 1.999 * model.l)
        a = np.arccos(r / (2 * model.l))
        q[3 + 2 * k], q[4 + 2 * k] = np.arctan2(-d[0], -d[1]) + a - body[2], -2 * a
    return q


def reference(t, A, f):
    """Body sway, squat and pitch."""
    s, c = np.sin(f * t), np.cos(f * t)
    return np.array([0, 0.55, 0]) + A * s, A * f * c, -A * f * f * s


def simulate(controller, seed, T=2.0, dt=0.002):
    """Both feet stay on the ground while the needed force is inside the friction cone; otherwise the run ends."""
    rng = np.random.default_rng(seed)
    real, model = PlanarBiped(scale=1.1), PlanarBiped()       # the controller does not know 10 % of the trunk mass
    A, f, err = rng.uniform([0.02, 0.03, 0.05], [0.05, 0.06, 0.15]), rng.uniform(3, 6, 3), []
    feet = np.array([[0.2, 0], [-0.2, 0.0]])
    r, rd, _ = reference(0, A, f)
    q = stand_pose(model, r, feet)
    J = model.dynamics(q, np.zeros(7))[2]
    qd = np.r_[rd, -np.linalg.solve(J[:, 3:], J[:, :3] @ rd)]
    for k in range(int(T / dt)):
        r, rd, rdd = reference(k * dt, A, f)
        tau = np.clip(controller(model, q, qd, r, rd, rdd, feet), -80, 80)
        M, b, J, Jd = real.dynamics(q, qd)
        K = np.block([[M, -J.T], [J, np.zeros((4, 4))]])
        drift = (real.points(q)[2] - feet).ravel()
        x = np.linalg.solve(K, np.r_[np.r_[0, 0, 0, tau] - b, -Jd - 100 * J @ qd - 2500 * drift])
        fc = x[7:].reshape(2, 2)
        if (fc[:, 1] < 0).any() or (np.abs(fc[:, 0]) > 0.8 * fc[:, 1] + 1).any() or abs(q[2]) > 1:
            return None
        qd = qd + x[:7] * dt
        q = q + qd * dt
        if k * dt > 0.3:
            err.append(np.linalg.norm(q[:3] - r))
    return rms(err)


def wbc(model, q, qd, r, rd, rdd, feet, kp=200.0, kd=28.0):
    return whole_body_qp(model, q, qd, rdd + kp * (r - q[:3]) + kd * (rd - qd[:3]))[0]


def joint_pd(model, q, qd, r, rd, rdd, feet, kp=400.0, kd=10.0):
    """Reference: joint servo to the pose from inverse kinematics, no dynamic model."""
    return kp * (stand_pose(model, r, feet) - q)[3:] - kd * qd[3:]


def check(seed, n=3):
    a, b = ([simulate(c, [seed, i]) for i in range(n)] for c in (wbc, joint_pd))
    v, r = (np.mean([1.0 if x is None else x for x in e]) for e in (a, b))
    return outcome("RMS body error (m, rad)", v, r, ok=None not in a,
                   notes=f"{n} motions of 2 s (sway, squat, pitch), 10 % more trunk mass than modelled; reference: joint PD "
                         f"({sum(x is None for x in b)} of {n} lost a foot contact, counted as 1.0)")
