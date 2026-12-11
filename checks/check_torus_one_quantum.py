#!/usr/bin/env python3
"""Explicit pair (phi, psi) : T^2 -> S^2 with degrees (1, 0) and J_phi + J_psi > 0 everywhere, so that 1 belongs to q(T^2).
This is the example of Section 5.1 of the paper: Theorem 1 with (a, b) = (1, 0), made explicit on the torus.

T^2 = R^2/Z^2 with coordinates (x, y).  phi: on 0 <= y < 1/2 the polar angle is pi*g(y) and the longitude -2*pi*x (it covers the sphere
once); on 1/2 <= y < 1 it runs back from the south to the north pole along a fixed meridian (rank one, J_phi = 0).  So J_phi >= 0, deg phi = 1,
and J_phi = 0 exactly outside the band 0.05 < y < 0.45.  psi = inverse stereographic image of eps * rho(y) * exp(-2 pi i x), with
rho = chi * (3 - u), u = y - 0.3 mod 1: an orientation-preserving immersion of the annulus where chi = 1 (which contains the zero set of
J_phi), cut off inside the band where J_phi > 0.  This is Lemma 9 of Chamseddine-Connes-Mukhanov (Lemma 2 of the paper) made explicit.
Both Jacobians depend on y only (rotation invariance in x), so positivity is a one-dimensional check, done on 2e6 points with a
Lipschitz margin.  Jacobians are J = det(P, P_x, P_y)/(4 pi), i.e. relative to the unit-area form of S^2 and dx dy.
"""
import numpy as np
def f(u):  u = np.asarray(u, float); out = np.zeros_like(u); m = u > 0; out[m] = np.exp(-1/u[m]); return out
def fp(u): u = np.asarray(u, float); out = np.zeros_like(u); m = u > 0; out[m] = np.exp(-1/u[m])/u[m]**2; return out
def S(t):  a, b = f(t), f(1-t); return a/(a+b)
def Sp(t): a, b = f(t), f(1-t); return (fp(t)*b + a*fp(1-t))/(a+b)**2
def step(y, y0, y1):                  # smooth step from 0 at y0 to 1 at y1, and its y-derivative
    t = (y-y0)/(y1-y0); return S(t), Sp(t)/(y1-y0)
SG = -1.0                             # sign of longitude; chosen so that deg phi = +1 with the outward orientation
def phi(x, y):
    """returns phi, phi_x, phi_y as (...,3) arrays; y in [0,1)"""
    y = np.mod(y, 1.0); first = y < 0.5
    g1, g1p = step(y, 0.05, 0.45); g2, g2p = step(y, 0.55, 0.95)
    th = np.where(first, np.pi*g1, np.pi*(1-g2)); thy = np.where(first, np.pi*g1p, -np.pi*g2p)
    lam = np.where(first, SG*2*np.pi*x, 0.0); lamx = np.where(first, SG*2*np.pi, 0.0)
    st, ct, sl, cl = np.sin(th), np.cos(th), np.sin(lam), np.cos(lam)
    P = np.stack([st*cl, st*sl, ct], -1)
    Px = np.stack([-st*sl*lamx, st*cl*lamx, 0*st], -1)
    Py = np.stack([ct*cl*thy, ct*sl*thy, -st*thy], -1)
    return P, Px, Py
def rho(y):
    u = np.mod(y-0.3, 1.0)
    up, upp = step(u, 0.02, 0.08); dn, dnp = step(u, 0.82, 0.88)
    chi = up*(1-dn); chip = upp*(1-dn) - up*dnp
    r, rp = 3-u, -1.0
    return chi*r, chip*r + chi*rp
def psi(x, y, eps):
    rh, rhp = rho(y)
    w = -2*np.pi*x                    # angular direction chosen so that J_psi > 0 where chi = 1
    a, b = eps*rh*np.cos(w), eps*rh*np.sin(w)
    ax, bx = 2*np.pi*b, -2*np.pi*a; ay, by = eps*rhp*np.cos(w), eps*rhp*np.sin(w)
    D = 1+a*a+b*b
    P = np.stack([2*a/D, 2*b/D, (a*a+b*b-1)/D], -1)
    Pa = np.stack([2/D-4*a*a/D**2, -4*a*b/D**2, 2*a/D-2*a*(a*a+b*b-1)/D**2], -1)
    Pb = np.stack([-4*a*b/D**2, 2/D-4*b*b/D**2, 2*b/D-2*b*(a*a+b*b-1)/D**2], -1)
    Px = Pa*ax[..., None] + Pb*bx[..., None]; Py = Pa*ay[..., None] + Pb*by[..., None]
    return P, Px, Py
def jac(P, Px, Py): return np.einsum('...i,...i->...', P, np.cross(Px, Py))/(4*np.pi)   # unit-area normalisation

res = []
def check(n, ok): res.append(bool(ok)); print(("PASS " if ok else "FAIL ")+n)
rng = np.random.default_rng(0); xs, ys = rng.random(200), rng.random(200); h = 1e-6
errs = []
for F, kw in ((phi, {}), (psi, {'eps': 0.3})):
    P, Px, Py = F(xs, ys, **kw)
    errs.append(np.abs((F(xs+h, ys, **kw)[0]-F(xs-h, ys, **kw)[0])/(2*h) - Px).max())
    errs.append(np.abs((F(xs, ys+h, **kw)[0]-F(xs, ys-h, **kw)[0])/(2*h) - Py).max())
check(f"analytic derivatives of phi and psi agree with finite differences (max error {max(errs):.1e})", max(errs) < 1e-6)
EPS = 0.02
d = max(np.abs(jac(*phi(xs, ys)) - jac(*phi(0*xs, ys))).max(), np.abs(jac(*psi(xs, ys, EPS)) - jac(*psi(0*xs, ys, EPS))).max())
check(f"both Jacobians are independent of x (max difference {d:.1e})", d < 1e-12)
N = 2_000_000; Y = (np.arange(N)+0.5)/N; X0 = np.zeros_like(Y); hy = 1.0/N
Jf = jac(*phi(X0, Y)); Jp = jac(*psi(X0, Y, EPS))
check(f"J_phi >= 0 everywhere (min {Jf.min():.1e}) and deg phi = integral of J_phi = {Jf.mean():.10f}", Jf.min() >= 0 and abs(Jf.mean()-1) < 1e-9)
zero = Jf <= 1e-12; u = np.mod(Y-0.3, 1); inner = (u >= 0.08) & (u <= 0.82)
check(f"the zero set of J_phi lies where chi = 1, and J_psi > 0 there (min {Jp[inner].min():.2e})", np.all(inner[zero]) and Jp[inner].min() > 0)
z = psi(X0, Y, EPS)[0][:, 2]
check(f"psi stays in a cap around the south pole (max z = {z.max():.4f}), so deg psi = 0; integral of J_psi = {Jp.mean():.1e}",
      z.max() < 0 and abs(Jp.mean()) < 1e-9)
S_ = Jf + Jp; L = np.abs(np.diff(S_)).max()/hy
check(f"eps = {EPS}: min(J_phi + J_psi) = {S_.min():.3e} at y = {Y[S_.argmin()]:.4f}; with the Lipschitz margin L*h = {L*hy:.1e} the sum is > 0 on the whole torus",
      S_.min() - L*hy > 0)
S5 = Jf + jac(*psi(X0, Y, 0.05))
check(f"eps = 0.05 is too large: min(J_phi + J_psi) = {S5.min():.2f} < 0 in the cut-off zone (the second map must be small where it is cut off)", S5.min() < 0)
from math import gcd
check("degrees (1, 0): one quantum, a primitive pair (gcd = 1)", gcd(1, 0) == 1)
print(f"\n{sum(res)} PASS, {len(res)-sum(res)} FAIL")
