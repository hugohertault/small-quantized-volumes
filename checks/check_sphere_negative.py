#!/usr/bin/env python3
"""Explicit pairs (Phi, Psi) : S^n -> S^n with degrees (a, -k), a > k >= 1, and J_Phi + J_Psi > 0 everywhere
(Section 5.2 of the paper, illustrating Theorem 1 for pairs with a negative degree).  Cases: n = 2, 3, 4 and
(a, -k) = (2, -1), (3, -2), (5, -4), (3, -1).

S^n = {(z, x) in C x R^(n-1) : |z|^2 + |x|^2 = 1},  r = |z|,  theta = arg z,  omega = x/|x|.  Sigma = {z = 0}.
With alpha the volume form of total mass 1, the region {|z| >= r} has volume u(r) = (1 - r^2)^((n-1)/2).
A map  (z, x) -> (P(r) e^{i q theta}, sqrt(1 - P^2) omega)  has Jacobian  q dU/du  with  U = (1 - P^2)^((n-1)/2).

  Phi = g_a :  P = rho(r), q = a,  rho = r^a near 0 and rho = r for r >= delta.  J >= 0, zero only on Sigma, J = a on {r >= delta}.
  Psi = iota o ghat, iota the reflection of the last coordinate, and ghat given by
        r >= delta :  P = sigma(r), q = k, with U = H(u), H(u) = int_0^u eta, eta <= c1 (a k-fold wrapping of {r >= delta},
                      which holds the fraction u(delta) of the volume, over the whole sphere): J_ghat = k eta(u) <= k c1 < a;
        r <= delta :  P = eps tau(r), q = -1, tau = r near 0 and tau = 0 (flat) at r = delta: near Sigma, Psi is the small
                      orientation-preserving immersion of Lemma 2, cut off where J_Phi is bounded below.
Both Jacobians depend on r only.  The radial formulas are checked against finite differences of the maps in the ambient
coordinates, then positivity is checked on a fine radial grid with a Lipschitz margin.   Run: python3 check_sphere_negative.py
"""
import numpy as np, warnings
warnings.filterwarnings("ignore")
res = []
def check(name, ok): res.append(bool(ok)); print(("PASS " if ok else "FAIL ") + name)

def f(u):  u = np.asarray(u, float); out = np.zeros_like(u); m = u > 0; out[m] = np.exp(-1/u[m]); return out
def fp(u): u = np.asarray(u, float); out = np.zeros_like(u); m = u > 0; out[m] = np.exp(-1/u[m])/u[m]**2; return out
def S(t):  t = np.clip(t, 0, 1); a, b = f(t), f(1-t); return a/(a+b)
def Sp(t): t = np.clip(t, 0, 1); a, b = f(t), f(1-t); return (fp(t)*b + a*fp(1-t))/(a+b)**2

DELTA, A0, R0, EPS = 0.10, 0.03, 0.04, 0.004     # rho = r on [DELTA, 1]; rho = r^a on [0, A0]; tau = r on [0, R0]; size of the immersion

class Pair:
    def __init__(self, n, a, k):
        self.n, self.a, self.k = n, a, k
        self.e = (n-1)/2
        self.u2 = (1-DELTA**2)**self.e                      # volume fraction of {r >= DELTA}
        ua, ub, uc = 0.02*self.u2, 0.08*self.u2, 0.93*self.u2
        self.ug = np.linspace(0, self.u2, 400001)
        sh1 = S((self.ug-ua)/(ub-ua)); sh2 = 1 - S((self.ug-uc)/(self.u2-uc))
        I = lambda y: np.concatenate([[0], np.cumsum(0.5*(y[1:]+y[:-1])*np.diff(self.ug))])
        I0, I1 = I(sh2)[-1], I(sh1*sh2)[-1]
        self.c1 = 1 + (1-I0)/I1                             # eta = (1 + (c1-1) sh1) sh2 has integral 1
        self.ua, self.ub, self.uc = ua, ub, uc
        self.Hg = I((1+(self.c1-1)*sh1)*sh2); self.Hg[-1] = 1.0
    def eta(self, u):
        return (1+(self.c1-1)*S((u-self.ua)/(self.ub-self.ua)))*(1-S((u-self.uc)/(self.u2-self.uc)))
    def H(self, u): return np.interp(u, self.ug, self.Hg)
    # radial profiles
    def rho(self, r):
        b = S((r-A0)/(DELTA-A0)); return (1-b)*r**self.a + b*r
    def rhop(self, r):
        b = S((r-A0)/(DELTA-A0)); bp = Sp((r-A0)/(DELTA-A0))/(DELTA-A0)
        return (1-b)*self.a*r**(self.a-1) + b + bp*(r - r**self.a)
    def tau(self, r):  return r*(1-S((r-R0)/(DELTA-R0)))
    def taup(self, r): return (1-S((r-R0)/(DELTA-R0))) - r*Sp((r-R0)/(DELTA-R0))/(DELTA-R0)
    def sigma(self, r):
        U = self.H((1-r**2)**self.e); return np.sqrt(np.clip(1-U**(1/self.e), 0, 1))
    # radial Jacobians (relative to the unit-mass volume form)
    def w(self, r): return r*(1-r**2)**(self.e-1)
    def JPhi(self, r):
        p = self.rho(r); return self.a*p*self.rhop(r)*(1-p**2)**(self.e-1)/self.w(r)
    def JPsi(self, r):
        r = np.asarray(r, float); out = np.empty_like(r); o = r >= DELTA
        out[o] = -self.k*self.eta((1-r[o]**2)**self.e)
        t = self.tau(r[~o]); out[~o] = EPS**2*t*self.taup(r[~o])*(1-EPS**2*t**2)**(self.e-1)/self.w(r[~o])
        return out
    # the maps in ambient coordinates, V = (Re z, Im z, x)
    def Phi(self, V):
        z = V[:, 0]+1j*V[:, 1]; r = np.abs(z); p = self.rho(r)
        zz = np.where(r > 0, p/np.maximum(r, 1e-300)**self.a, 1.0)*z**self.a
        s = np.sqrt(np.clip(1-p**2, 0, 1))/np.sqrt(np.maximum(1-r**2, 1e-300))
        return np.column_stack([zz.real, zz.imag, s[:, None]*V[:, 2:]])
    def Psi(self, V):
        z = V[:, 0]+1j*V[:, 1]; r = np.abs(z); o = r >= DELTA
        ph = z/np.maximum(r, 1e-300)
        P = np.where(o, self.sigma(r), EPS*self.tau(r))
        zz = np.where(o, P*ph**self.k, P*np.conj(ph))
        s = np.sqrt(np.clip(1-P**2, 0, 1))/np.sqrt(np.maximum(1-r**2, 1e-300))
        out = np.column_stack([zz.real, zz.imag, s[:, None]*V[:, 2:]]); out[:, -1] *= -1      # iota
        return out

def jac_fd(F, V, h=2e-6):
    """Jacobian of F : S^n -> S^n at the points V, by central differences in an orthonormal tangent frame."""
    N, d = V.shape; A = np.random.default_rng(0).normal(size=(d, d)); E = []
    for j in range(d-1):
        e = np.tile(A[j], (N, 1)); e -= (e*V).sum(1)[:, None]*V
        for q in E: e -= (e*q).sum(1)[:, None]*q
        e /= np.linalg.norm(e, axis=1)[:, None]; E.append(e)
    cols = []
    for e in E:
        Vp = V+h*e; Vp /= np.linalg.norm(Vp, axis=1)[:, None]; Vm = V-h*e; Vm /= np.linalg.norm(Vm, axis=1)[:, None]
        cols.append((F(Vp)-F(Vm))/(2*h))
    return np.linalg.det(np.stack([F(V)]+cols, axis=2))/np.linalg.det(np.stack([V]+E, axis=2))

rng = np.random.default_rng(1)
def sample(n, N, rlo, rhi):
    r = rng.uniform(rlo, rhi, N); th = rng.uniform(0, 2*np.pi, N)
    w = rng.normal(size=(N, n-1)); w /= np.linalg.norm(w, axis=1)[:, None]
    return np.column_stack([r*np.cos(th), r*np.sin(th), np.sqrt(1-r**2)[:, None]*w]), r

# 1. the radial formulas agree with the ambient maps
err = 0.0
for n in (2, 3, 4):
    p = Pair(n, 3, 2)
    for lo, hi in ((0.002, 0.099), (0.101, 0.97)):
        V, r = sample(n, 20000, lo, hi)
        err = max(err, np.abs(jac_fd(p.Phi, V) - p.JPhi(r)).max(), np.abs(jac_fd(p.Psi, V) - p.JPsi(r)).max())
check(f"radial Jacobian formulas agree with finite differences of the ambient maps, n = 2, 3, 4 (max error {err:.1e})", err < 2e-4)
p = Pair(4, 2, 1); V, r = sample(4, 1000, 0.0, 0.0)
check("Phi fixes Sigma pointwise", np.abs(p.Phi(V) - V).max() < 1e-12)

# 2. positivity and degrees, case by case
N = 2_000_001; rg = np.linspace(0, 1, N)[1:-1]
ug = (np.arange(N)+0.5)/N                                   # midpoints in the volume variable u, for the degrees
for n in (2, 3, 4):
    for a, k in ((2, 1), (3, 2), (5, 4), (3, 1)):
        p = Pair(n, a, k); JF, JP = p.JPhi(rg), p.JPsi(rg); Ssum = JF+JP
        out = rg >= DELTA; inn = ~out
        Si = Ssum[inn]; d = np.abs(np.diff(Si)); local = (np.minimum(Si[1:], Si[:-1]) - d).min()   # grid value minus local variation
        ru = np.sqrt(1-ug**(1/p.e)); dF, dP = p.JPhi(ru).mean(), p.JPsi(ru).mean()                 # deg = int J du
        ok = (JF.min() >= 0 and np.abs(JF[out]-a).max() < 1e-12 and k*p.c1 < a and Ssum[out].min() >= a-k*p.c1-1e-12
              and local > 0 and abs(dF-a) < 1e-5 and abs(dP+k) < 1e-5)
        check(f"n = {n}, degrees ({a}, {-k}): k c1 = {k*p.c1:.3f} < a; min(J_Phi + J_Psi) = {Ssum[out].min():.3f} on r >= {DELTA}, "
              f"{Si.min():.2e} on r < {DELTA} (at r = {rg[inn][Si.argmin()]:.1e}); degrees by quadrature {dF:.6f}, {dP:.6f}", ok)

print(f"\n{sum(res)} PASS, {len(res)-sum(res)} FAIL")
