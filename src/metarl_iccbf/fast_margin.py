"""The inter-sample margins of docking and inspection, compiled with Numba instead of built with daceypy.

Same mathematics as `docking/barriers.py` (`ICCBF.getmargin`) and `inspection/margin.py`
(`getmargin_koz`, `_kiz`, `_sun`): order-4 Taylor polynomials of the ICCBF, bounded on the same
box. A polynomial is an array of its coefficients (126 for docking's 5 variables, 210 for
inspection's 6), and tables made once say which terms multiply into which. The margins agree with
daceypy's to about 14 digits (tests/test_fast_margin.py) and are 30 to 40 times faster.

Used when an environment is made with fast_margin=True. Off by default, so the paper's models are
simulated exactly as they were trained.
"""

from __future__ import annotations

import itertools

import numba as nb
import numpy as np

from metarl_iccbf.docking.barriers import ICCBF, MARGIN_BOX
from metarl_iccbf.inspection.margin import ICCBFInspectionDA

ORDER = 4


def _tables(nv: int):
    """Exponents, how many terms each term can multiply, products, derivatives, and even terms."""
    mono = sorted((e for e in itertools.product(range(ORDER + 1), repeat=nv) if sum(e) <= ORDER),
                  key=lambda e: (sum(e), tuple(-i for i in e)))
    index = {e: i for i, e in enumerate(mono)}
    exps = np.array(mono, np.int64)
    deg = exps.sum(1)
    upto = np.array([(deg <= ORDER - d).sum() for d in deg], np.int64)
    product = np.full((len(mono), len(mono)), -1, np.int64)
    for i, a in enumerate(mono):
        for j in range(upto[i]):
            product[i, j] = index[tuple(p + q for p, q in zip(a, mono[j]))]
    derivative = np.full((nv, len(mono)), -1, np.int64)
    for v in range(nv):
        for i, e in enumerate(mono):
            if e[v]:
                derivative[v, i] = index[tuple(p - (k == v) for k, p in enumerate(e))]
    even = np.array([all(p % 2 == 0 for p in e) for e in mono])
    return exps, upto, product, derivative, even


DOCKING = _tables(5)
INSPECTION = _tables(6)


@nb.njit(cache=True)
def _mul(a, b, UP, MUL):
    c = np.zeros_like(a)
    for i in range(a.size):
        ai = a[i]
        if ai != 0.0:
            for j in range(UP[i]):
                c[MUL[i, j]] += ai * b[j]
    return c


@nb.njit(cache=True)
def _deriv(a, v, E, DER):
    c = np.zeros_like(a)
    for i in range(a.size):
        if DER[v, i] >= 0:
            c[DER[v, i]] = a[i] * E[i, v]
    return c


@nb.njit(cache=True)
def _compose(a, t, UP, MUL):
    """t[0] + t[1] d + ... + t[4] d^4, where d is a without its constant term."""
    d = a.copy()
    d[0] = 0.0
    c = np.zeros_like(a)
    c[0] = t[4]
    for k in (3, 2, 1, 0):
        c = _mul(d, c, UP, MUL)
        c[0] += t[k]
    return c


@nb.njit(cache=True)
def _sqrt(a, UP, MUL):
    s = np.sqrt(a[0])
    q = 1.0 / a[0]
    return _compose(a, np.array([s, s * q / 2, -s * q * q / 8, s * q**3 / 16, -5 * s * q**4 / 128]), UP, MUL)


@nb.njit(cache=True)
def _inv(a, UP, MUL):
    q = 1.0 / a[0]
    return _compose(a, np.array([q, -q * q, q**3, -q**4, q**5]), UP, MUL)


@nb.njit(cache=True)
def _scales(E, hw):
    s = np.ones(E.shape[0])
    for i in range(E.shape[0]):
        for v in range(E.shape[1]):
            s[i] *= hw[v] ** E[i, v]
    return s


@nb.njit(cache=True)
def _maxabs(a, sc, EVEN):
    """Bound on |a| over the box, as daceypy's bounder: even terms keep their sign, odd ones don't."""
    lo = hi = a[0]
    for i in range(1, a.size):
        c = a[i] * sc[i]
        if EVEN[i]:
            if c > 0:
                hi += c
            else:
                lo += c
        else:
            hi += abs(c)
            lo -= abs(c)
    return max(abs(lo), abs(hi))


@nb.njit(cache=True)
def _lip(a, sc, E, DER, EVEN):
    s = 0.0
    for v in range(E.shape[1]):
        s += _maxabs(_deriv(a, v, E, DER), sc, EVEN) ** 2
    return np.sqrt(s)


@nb.njit(cache=True)
def _lie(db, f, nf, UP, MUL):
    c = np.zeros_like(db[0])
    for i in range(nf):
        c += _mul(f[i], db[i], UP, MUL)
    return c


@nb.njit(cache=True)
def _grad(a, nv, E, DER):
    out = np.empty((nv, a.size))
    for v in range(nv):
        out[v] = _deriv(a, v, E, DER)
    return out


@nb.njit(cache=True)
def _iccbf(h, f, nv, iv, nu, k1, k2, umax, invm, E, UP, MUL, DER):
    """b2, Lf b2 and Lg b2 (one row per thrust axis; the velocities start at variable iv)."""
    b1 = _lie(_grad(h, nv, E, DER), f, nv, UP, MUL) + k1 * h
    db1 = _grad(b1, nv, E, DER)
    b2 = _lie(db1, f, nv, UP, MUL) + k2 * b1
    for i in range(nu):
        lg = db1[iv + i] * invm
        b2 = b2 + lg * (-umax if lg[0] > 0.0 else umax)
    db2 = _grad(b2, nv, E, DER)
    return b2, _lie(db2, f, nv, UP, MUL), db2[iv:iv + nu] * invm


@nb.njit(cache=True)
def _docking(x0, a1, a2, hslack, T, mu, r, gamma, rho, m, om, umax, hw, E, UP, MUL, DER, EVEN):
    N = E.shape[0]
    n = np.sqrt(mu / r**3)
    X = np.zeros((5, N))
    for v in range(5):
        X[v, 0] = x0[v]
        X[v, v + 1] = 1.0
    c, s = np.cos(x0[4]), np.sin(x0[4])
    c5 = _compose(X[4], np.array([c, -s, -c / 2, s / 6, c / 24]), UP, MUL)
    s5 = _compose(X[4], np.array([s, c, -s / 2, -c / 6, s / 24]), UP, MUL)
    x1r = X[0].copy()
    x1r[0] += r
    rc = _sqrt(_mul(x1r, x1r, UP, MUL) + _mul(X[1], X[1], UP, MUL), UP, MUL)
    i3 = _inv(_mul(_mul(rc, rc, UP, MUL), rc, UP, MUL), UP, MUL)
    f = np.zeros((5, N))
    f[0] = X[2]
    f[1] = X[3]
    f[2] = n * n * X[0] + 2 * n * X[3] - _mul(mu * x1r, i3, UP, MUL)
    f[2, 0] += mu / (r * r)
    f[3] = n * n * X[1] - 2 * n * X[2] - _mul(mu * X[1], i3, UP, MUL)
    f[4, 0] = om
    p1 = X[0] - rho * c5
    p2 = X[1] - rho * s5
    dot = _mul(p1, c5, UP, MUL) + _mul(p2, s5, UP, MUL)
    h = _mul(dot, _inv(_sqrt(_mul(p1, p1, UP, MUL) + _mul(p2, p2, UP, MUL), UP, MUL), UP, MUL), UP, MUL)
    h[0] -= np.cos(gamma)
    b2, Lf, Lg = _iccbf(h, f, 5, 2, 2, a1, a2, umax, 1.0 / m, E, UP, MUL, DER)
    sc = _scales(E, hw)
    l1, l2 = _lip(Lg[0], sc, E, DER, EVEN), _lip(Lg[1], sc, E, DER, EVEN)
    L = _lip(Lf, sc, E, DER, EVEN) + np.sqrt(l1 * l1 + l2 * l2) * abs(umax) + abs(hslack) * _lip(b2, sc, E, DER, EVEN)
    M1, M2, M3, M4 = _maxabs(f[0], sc, EVEN), _maxabs(f[1], sc, EVEN), _maxabs(f[2], sc, EVEN), _maxabs(f[3], sc, EVEN)
    M34 = np.sqrt(M3 * M3 + M4 * M4) + abs(umax) / abs(m)
    nu = L * T * np.sqrt(M1 * M1 + M2 * M2 + M34 * M34 + om * om)
    return nu, Lg[0, 0], Lg[1, 0], Lf[0], b2[0]


@nb.njit(cache=True)
def _inspection(kind, x0, k1, k2, hslack, T, hw, rs, n, m, rho1, rho2, cth, umax, E, UP, MUL, DER, EVEN):
    """kind 0: keep-out zone, 1: keep-in zone, 2: Sun."""
    N = E.shape[0]
    X = np.zeros((6, N))
    for v in range(6):
        X[v, 0] = x0[v]
        X[v, v + 1] = 1.0
    f = np.zeros((6, N))
    f[0] = X[3]
    f[1] = X[4]
    f[2] = X[5]
    f[3] = 3 * n * n * X[0] + 2 * n * X[4]
    f[4] = -2 * n * X[3]
    f[5] = -n * n * X[2]
    r2 = _mul(X[0], X[0], UP, MUL) + _mul(X[1], X[1], UP, MUL) + _mul(X[2], X[2], UP, MUL)
    if kind < 2:
        alpha = 1.0 / max(1e-12, rho2**2 - rho1**2)
        if kind == 0:
            h = r2.copy()
            h[0] -= rho1 * rho1
        else:
            h = -r2
            h[0] += rho2 * rho2
        h = h * alpha
    else:
        h = _mul(X[0] * rs[0] + X[1] * rs[1] + X[2] * rs[2], _inv(_sqrt(r2, UP, MUL), UP, MUL), UP, MUL)
        h[0] += cth
    b2, Lf, Lg = _iccbf(h, f, 6, 3, 3, k1, k2, umax, 1.0 / m, E, UP, MUL, DER)
    sc = _scales(E, hw)
    L = _lip(Lf, sc, E, DER, EVEN) + abs(hslack) * _lip(b2, sc, E, DER, EVEN)
    for i in range(3):
        L += abs(umax) * _lip(Lg[i], sc, E, DER, EVEN)
    s = np.abs(x0) + hw
    mu_ = abs(umax) / max(1e-12, abs(m))
    n = abs(n)
    D = np.sqrt(s[3]**2 + s[4]**2 + s[5]**2 + (3 * n * n * s[0] + 2 * n * s[4] + mu_)**2
                + (2 * n * s[3] + mu_)**2 + (n * n * s[2] + mu_)**2)
    return L * T * D, Lg[0, 0], Lg[1, 0], Lg[2, 0], Lf[0], b2[0]


class FastDockingICCBF(ICCBF):
    """docking/barriers.py's ICCBF with a compiled getmargin."""

    def getmargin(self, x0, a1, a2, hslack, tstep):
        nu, *vals = _docking(np.asarray(x0, float).ravel(), float(a1), float(a2), float(hslack), float(tstep),
                             float(self.mu), float(self.r), float(self.gamma), float(self.rho), float(self.m),
                             float(self.om), float(self.umax), MARGIN_BOX, *DOCKING)
        return float(nu), tuple(vals)


class FastInspectionMargin(ICCBFInspectionDA):
    """inspection/margin.py's margins, compiled. `da_order` must stay 4, as the environment uses it."""

    def _fast(self, kind, x0, k1, k2, hslack, tstep, half_width6, rs, da_order):
        if da_order != ORDER:
            raise ValueError(f"the compiled margin is order {ORDER}, not {da_order}")
        nu, *vals = _inspection(kind, np.asarray(x0, float).ravel(), float(k1), float(k2), float(hslack),
                                float(tstep), np.asarray(half_width6, float), rs, self.n, self.m, self.rho_koz,
                                self.rho_kiz, float(np.cos(self.alpha_fov / 2.0)), self.u_max, *INSPECTION)
        return float(nu), tuple(vals)

    def getmargin_koz(self, x0, k1, k2, hslack, tstep, half_width6, da_order=4):
        return self._fast(0, x0, k1, k2, hslack, tstep, half_width6, np.zeros(3), da_order)

    def getmargin_kiz(self, x0, k1, k2, hslack, tstep, half_width6, da_order=4):
        return self._fast(1, x0, k1, k2, hslack, tstep, half_width6, np.zeros(3), da_order)

    def getmargin_sun(self, x0, k1, k2, hslack, tstep, half_width6, rsun_unit, da_order=4):
        rs = np.asarray(rsun_unit, float).reshape(3)
        size = float(np.linalg.norm(rs))
        rs = rs / size if size >= 1e-12 else np.array([1.0, 0.0, 0.0])
        return self._fast(2, x0, k1, k2, hslack, tstep, half_width6, rs, da_order)
