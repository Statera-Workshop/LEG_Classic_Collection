"""Models used by the checks of this collection (not an algorithm)."""
import numpy as np

from classic_kit import G


def lipm(x, v, foot, t, height):
    """Linear inverted pendulum: state of the centre of mass after t seconds over a fixed foot point."""
    w = np.sqrt(G / height)
    c, s = np.cosh(w * t), np.sinh(w * t)
    return foot + (x - foot) * c + v / w * s, (x - foot) * w * s + v * c


class PlanarBiped:
    """Sagittal robot with a trunk and two legs (hip, knee). State: x, z, pitch, hip1, knee1, hip2, knee2."""
    n, legs, mu = 7, 2, 0.6

    def __init__(self, trunk=20.0, thigh=3.0, shank=1.5, l=0.35, hips=(0.2, -0.2), scale=1.0):
        self.l, self.hips = l, hips
        self.links = [(trunk * scale, 0.8 * scale)] + [(thigh, thigh * l * l / 12), (shank, shank * l * l / 12)] * 2

    def points(self, q):
        """Centres of mass (5 x 2), link angles (5) and feet (2 x 2)."""
        x, z, p = q[:3]
        com, ang, feet = [np.array([x, z])], [p], []
        for k, h in enumerate(self.hips):
            a, b = p + q[3 + 2 * k], p + q[3 + 2 * k] + q[4 + 2 * k]
            hip = np.array([x + h * np.cos(p), z - h * np.sin(p)])
            down = lambda t: np.array([-np.sin(t), -np.cos(t)])
            knee = hip + self.l * down(a)
            com += [hip + self.l / 2 * down(a), knee + self.l / 2 * down(b)]
            ang += [a, b]
            feet.append(knee + self.l * down(b))
        return np.array(com), np.array(ang), np.array(feet)

    def jacobians(self, q, h=1e-6):
        """d(com), d(angles), d(feet) by central differences."""
        out = [np.zeros((5, 2, 7)), np.zeros((5, 7)), np.zeros((2, 2, 7))]
        for i in range(7):
            e = np.zeros(7)
            e[i] = h
            for o, a, b in zip(out, self.points(q + e), self.points(q - e)):
                o[..., i] = (a - b) / (2 * h)
        return out

    def dynamics(self, q, qd, h=1e-5):
        """Mass matrix M, bias (Coriolis + gravity), foot Jacobian (4 x 7) and its rate times qd."""
        Jc, Ja, Jf = self.jacobians(q)
        Jc2, _, Jf2 = self.jacobians(q + h * qd)
        ac, af = (Jc2 - Jc) @ qd / h, ((Jf2 - Jf) @ qd / h).ravel()
        M, b = np.zeros((7, 7)), np.zeros(7)
        for (m, I), J, w, a in zip(self.links, Jc, Ja, ac):
            M += m * J.T @ J + I * np.outer(w, w)
            b += m * J.T @ (a + [0, G])
        return M, b, Jf.reshape(4, 7), af
