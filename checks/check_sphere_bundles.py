#!/usr/bin/env python3
"""Explicit pairs of degrees (1, 0) on the two S^2-bundles over S^2 (Section 5.3 of the paper, illustrating Theorem 3):
pairs (phi, psi) with J_phi + J_psi > 0 on the twisted bundle CP^2 # -CP^2
(transition v' = R_{arg w} v), which is not spin, and S^2 x S^2 (no twist).  Charts W+ = {|w| <= 1} x S^2, W- = {|w'| <= 1} x S^2,
w' = 1/w.  S^4 = {(z, x) in C x R^3 : |z|^2 + |x|^2 = 1}.
  phi on W+ : (w, v) -> (sqrt(1 - lam^2) e^{i arg w}, lam v): a diffeomorphism of {|w| < 0.8} x S^2 onto S^4 minus the circle {x = 0};
              lam = 0 for |w| >= 0.8, where phi = e^{i arg w} has rank one;
  phi on W- : w' -> (mu e^{-i arg w'}, sqrt(1 - mu^2) e_3), a map of rank two (J = 0);
  psi       : CCM Lemma 9 made explicit: eps * chi * E(w', v') near the south pole, E(w', v') = (Im w', (3 + Re w') v') an immersion
              of a neighbourhood of W-, cut off where J_phi is bounded below.
The zero set of J_phi is W- plus a collar: a neighbourhood of the fibre sphere, which has self-intersection 0 and carries w_2 = 0.
Run: python3 b4_ch7_beyond_spin.py  (about a minute)
"""
import numpy as np, warnings
warnings.filterwarnings("ignore")
res = []
def check(name, ok): res.append(bool(ok)); print(("PASS " if ok else "FAIL ") + name)
from math import pi
eta=0.2; eps=0.03
def step(x):
    x=np.clip(x,1e-12,1-1e-12); f=lambda y: np.exp(-1/y); return f(x)/(f(x)+f(1-x))
def lam(r):  # sqrt(1-r^2) near 0, strictly decreasing, 0 (flat) for r >= 1-eta
    s=np.where(r<=0.3,0.0,np.where(r>=1-eta,1.0,step((r-0.3)/(1-eta-0.3))))
    return np.sqrt(np.clip(1-r**2,0,1))*(1-s)
def mu(r):   # r near 0, increasing, = 1 (flat) for r >= 0.9
    s=np.where(r<=0.2,0.0,np.where(r>=0.9,1.0,step((r-0.2)/0.7)))
    return (1-s)*r+s
def chi(rw):  # in W+ radius |w|: 1 for |w|>=0.7, 0 for |w|<=0.6
    return np.where(rw>=0.7,1.0,np.where(rw<=0.6,0.0,step((rw-0.6)/0.1)))
def Rz(al,v):  # rotation about z by angle al
    c,s=np.cos(al),np.sin(al); return np.column_stack([c*v[:,0]-s*v[:,1],s*v[:,0]+c*v[:,1],v[:,2]])
TW=1  # 1: twisted bundle (CP2#-CP2), 0: S2xS2
def to_minus(w,v): return 1/w, Rz(TW*np.angle(w),v)
def to_plus(wp,vp): w=1/wp; return w, Rz(-TW*np.angle(w),vp)
def phi_plus(w,v):
    r=np.abs(w); L=lam(r); ph=np.exp(1j*np.angle(w)); zr=np.sqrt(np.clip(1-L**2,0,1))
    # near r=0 use z = w * (zr/r) with zr = r exactly there
    z=np.where(r>1e-12, zr*ph, w)
    return np.column_stack([z.real,z.imag,L[:,None]*v])
def phi_minus(wp,vp):
    r=np.abs(wp); m=mu(r); ph=np.exp(-1j*np.angle(wp)); z=m*ph
    return np.column_stack([z.real,z.imag,np.zeros_like(r),np.zeros_like(r),np.sqrt(np.clip(1-m**2,0,1))])
SGN=1.0
def E(wp,vp): return np.column_stack([SGN*wp.imag,(3+wp.real)[:,None]*vp])
def sig(y):  # small y in R^4 -> near south pole
    P=np.column_stack([y,-np.ones(len(y))]); return P/np.linalg.norm(P,axis=1)[:,None]
def psi_minus(wp,vp):
    rw=1/np.maximum(np.abs(wp),1e-300); c=np.where(np.abs(wp)<1e-300,1.0,chi(rw))
    return sig(eps*c[:,None]*E(wp,vp))
def psi_plus(w,v):
    wp,vp=to_minus(np.where(np.abs(w)<1e-9,1e-9,w),v); c=chi(np.abs(w))
    return sig(eps*c[:,None]*E(wp,vp))
def jac(f,w,v,h=1e-6):
    # oriented chart frame: d/dRe w, d/dIm w, t1, t2 with t1 x t2 = v
    a=np.array([0.3,0.5,0.8]); t1=np.cross(v,a); t1/=np.linalg.norm(t1,axis=1)[:,None]; t2=np.cross(v,t1)
    F0=f(w,v); cols=[]
    for dw,dv in [(1,None),(1j,None),(0,t1),(0,t2)]:
        if dv is None: Fp=f(w+h*dw,v); Fm=f(w-h*dw,v)
        else:
            vp=v+h*dv; vp/=np.linalg.norm(vp,axis=1)[:,None]; vm=v-h*dv; vm/=np.linalg.norm(vm,axis=1)[:,None]
            Fp=f(w,vp); Fm=f(w,vm)
        cols.append((Fp-Fm)/(2*h))
    return np.linalg.det(np.stack([F0]+cols,axis=2))
rng = np.random.default_rng(0)
def samp(n, rmax, rmin=0.0):
    r = np.sqrt(rng.uniform(rmin**2, rmax**2, n)); th = rng.uniform(0, 2*pi, n); v = rng.normal(size=(n, 3)); v /= np.linalg.norm(v, axis=1)[:, None]
    return r*np.exp(1j*th), v
vol4 = 8*pi**2/3; A = pi*4*pi
# phi is well defined across the gluing: on the overlap both charts give e^{i arg w}, independent of the fibre (so of the twist)
w, v = samp(2000, 1.0, 0.999); wp, vp = 1/w, Rz(np.angle(w), v)
check("phi agrees on the overlap of the two charts and does not see the twist", np.abs(phi_plus(w, v) - phi_minus(wp, vp)).max() < 1e-9)
check("psi agrees on the overlap of the two charts (twisted bundle)", np.abs(psi_plus(w, v) - psi_minus(wp, vp)).max() < 1e-12)
w, v = samp(200000, 0.8); Jp = jac(phi_plus, w, v)
check(f"J_phi > 0 on {{|w| < 0.8}} (min {Jp[np.abs(w) < 0.78].min():.2e} on |w| < 0.78)", Jp[np.abs(w) < 0.78].min() > 0)
w, v = samp(100000, 1.0); check("J_phi = 0 on W- (rank two)", np.abs(jac(phi_minus, w, v)).max() < 1e-9)
for tw, name in ((1, "CP^2 # -CP^2 (twisted)"), (0, "S^2 x S^2")):
    TW = tw
    mins = []
    for f1, f2, rmin, rmax in [(phi_plus, psi_plus, 0, 1.0), (phi_plus, psi_plus, 0.55, 0.85), (phi_minus, psi_minus, 0, 1.0)]:
        w, v = samp(300000, rmax, rmin); mins.append((jac(f1, w, v) + jac(f2, w, v)).min())
    w, v = samp(600000, 1.0); dp = jac(phi_plus, w, v).mean()*A; dq = jac(psi_plus, w, v).mean()*A
    w, v = samp(600000, 1.0); dp += jac(phi_minus, w, v).mean()*A; dq += jac(psi_minus, w, v).mean()*A
    print(f"   {name}: min(J_phi + J_psi) = {min(mins):.3e};  deg phi = {dp/vol4:.4f}, deg psi = {dq/vol4:.2e}")
    check(f"{name}: J_phi + J_psi > 0 on 900000 points of both charts", min(mins) > 0)
    check(f"{name}: degrees (1, 0)", abs(dp/vol4 - 1) < 0.01 and abs(dq/vol4) < 1e-3)
print(f"\n{sum(res)} PASS, {len(res)-sum(res)} FAIL")
