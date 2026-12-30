"""Compare the quadratic programs of this collection with OSQP.   pip install -r requirements-check.txt"""
import sys

import numpy as np

import lib_kit
import srbd_mpc
import whole_body_qp
from bench import PlanarBiped
from classic_kit import G, solve_qp


def osqp(P, q, A, lo, hi, **_):
    import osqp as lib
    from scipy.sparse import csc_matrix
    m = lib.OSQP()
    m.setup(csc_matrix(np.triu(P)), q, csc_matrix(A), lo, hi, eps_abs=1e-9, eps_rel=1e-9, max_iter=200000, polishing=False, verbose=False)
    return m.solve().x


def swap(module, f):
    """Result of f with the teaching solver and with OSQP."""
    a = f()
    module.solve_qp = osqp
    try:
        return a, f()
    finally:
        module.solve_qp = solve_qp


def mpc():
    rng, c, worst = np.random.default_rng(777), srbd_mpc.ConvexMPC(), 0.0
    for k in range(20):
        x = np.r_[rng.normal(0, 0.05, 3), 0, 0, 0.28 + rng.normal(0, 0.01), rng.normal(0, 0.2, 3), rng.normal(0, 0.2, 3), G]
        feet, v = srbd_mpc.HIPS * [1, 1, 0] + np.r_[0.02, 0, 0], rng.uniform(-0.3, 0.5, 2)
        a, b = swap(srbd_mpc, lambda: c.forces(x, feet, k, v, 0.1))
        worst = max(worst, np.abs(a - b).max() / (srbd_mpc.MASS * G))
    return worst, 1e-3


def wbc():
    rng, m, worst = np.random.default_rng(777), PlanarBiped(), 0.0
    for _ in range(20):
        q = whole_body_qp.stand_pose(m, np.array([rng.uniform(-0.05, 0.05), rng.uniform(0.5, 0.6), rng.uniform(-0.1, 0.1)]), np.array([[0.2, 0], [-0.2, 0]]))
        a, b = swap(whole_body_qp, lambda: whole_body_qp.whole_body_qp(m, q, np.zeros(7), np.full(3, 0.5))[1])
        worst = max(worst, np.abs(a.sum(0) - b.sum(0)).max() / (32 * G))
    return worst, 1e-3


sys.exit(lib_kit.run([("srbd_mpc", "osqp", "foot force / body weight", mpc), ("whole_body_qp", "osqp", "total ground force / weight", wbc)]))
