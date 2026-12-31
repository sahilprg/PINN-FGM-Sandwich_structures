"""
Independent reference solutions for simply supported (Navier/diaphragm) FG sandwich plates.
  * exact 3D linear elasticity (state-space, 4th-order Magnus transfer matrix)
  * FSDT (k=5/6) with full A-B-D coupling and I0, I1, I2 inertia (what SHELL281 approximates)
  * CLPT
Supports: Type FGM-core (Model C: metal bottom face, graded core, ceramic top face),
          Type FGM-faces (Zenkour / Li et al. hard-core sandwich), arbitrary E(z), rho(z), nu.
Units SI. Load: bisinusoidal pressure q0 on the top surface, w reported at plate centre (mid-plane by default).
"""
import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq

AL = dict(E=70e9, rho=2707.0)
CER = dict(E=380e9, rho=3800.0)
NU = 0.3

def profile_fgm_core(h, r_bot, r_core, r_top, n, m=AL, c=CER, core_law="local"):
    """Model C / 'Type B': bottom metal face, power-law core (V_c=s^n, s=0 at bottom of core), top ceramic face.
    r_* are thickness ratios, e.g. (1,8,1)."""
    tot = r_bot + r_core + r_top
    z1, z2 = -h/2 + h*r_bot/tot, -h/2 + h*(r_bot+r_core)/tot
    def Vc(z):
        if z < z1: return 0.0
        if z > z2: return 1.0
        if core_law == "local":
            s = (z - z1)/(z2 - z1)
        else:   # literal global law (2z+h)/(2h) evaluated inside the core
            s = (2*z + h)/(2*h)
        return 1.0 if n == 0 else max(s, 0.0)**n
    bnds = [-h/2, z1, z2, h/2]
    return Vc, [b for i, b in enumerate(bnds) if i == 0 or b > bnds[i-1] + 1e-15]

def profile_fgm_faces(h, r_bot, r_core, r_top, n):
    """Zenkour / Li 'Type A' hard-core sandwich: metal-rich outer surfaces, ceramic core, power-law faces."""
    tot = r_bot + r_core + r_top
    z0, z1, z2, z3 = -h/2, -h/2 + h*r_bot/tot, -h/2 + h*(r_bot+r_core)/tot, h/2
    def Vc(z):
        if z < z1: return ((z - z0)/(z1 - z0))**n if n > 0 else 1.0
        if z <= z2: return 1.0
        return ((z - z3)/(z2 - z3))**n if n > 0 else 1.0
    bnds = [z0, z1, z2, z3]
    return Vc, [b for i, b in enumerate(bnds) if i == 0 or b > bnds[i-1] + 1e-15]

def props(Vc, m=AL, c=CER):
    E = lambda z: m["E"] + (c["E"] - m["E"])*Vc(z)
    rho = lambda z: m["rho"] + (c["rho"] - m["rho"])*Vc(z)
    return E, rho

# ---------------------------------------------------------------- exact 3D state space
def _Amat(z, E, rho, nu, p, q, om2):
    Ez = E(z); lam = Ez*nu/((1+nu)*(1-2*nu)); mu = Ez/(2*(1+nu)); c = lam + 2*mu; r = rho(z)
    # state Y = [U, V, W, Txz, Tyz, Szz]
    A = np.zeros((6, 6))
    A[0, 2] = -p; A[0, 3] = 1/mu
    A[1, 2] = -q; A[1, 4] = 1/mu
    A[2, 0] = lam*p/c; A[2, 1] = lam*q/c; A[2, 5] = 1/c          # W'
    Wp = A[2]                                                     # W' as row
    A[3] = -lam*p*Wp; A[3, 0] += c*p*p + mu*q*q - r*om2; A[3, 1] += (lam + mu)*p*q
    A[4] = -lam*q*Wp; A[4, 0] += (lam + mu)*p*q; A[4, 1] += c*q*q + mu*p*p - r*om2
    A[5, 3] = p; A[5, 4] = q; A[5, 2] = -r*om2
    return A

def transfer(E, rho, bnds, p, q, om2=0.0, nu=NU, nsub=60, z_stop=None):
    T = np.eye(6); g = 0.5/np.sqrt(3)
    for za, zb in zip(bnds[:-1], bnds[1:]):
        if z_stop is not None and za >= z_stop: break
        zb_eff = min(zb, z_stop) if z_stop is not None else zb
        zs = np.linspace(za, zb_eff, nsub + 1)
        for a, b in zip(zs[:-1], zs[1:]):
            dz = b - a; zm = 0.5*(a + b)
            A1 = _Amat(zm - g*dz, E, rho, nu, p, q, om2); A2 = _Amat(zm + g*dz, E, rho, nu, p, q, om2)
            Om = 0.5*dz*(A1 + A2) + (np.sqrt(3)/12)*dz*dz*(A2 @ A1 - A1 @ A2)
            T = expm(Om) @ T
    return T

def exact3d_bending(E, rho, bnds, a, b, q0=1.0, nu=NU, nsub=60, z_out=0.0):
    p, q = np.pi/a, np.pi/b
    T = transfer(E, rho, bnds, p, q, 0.0, nu, nsub)
    # bottom tractions zero; top: Txz=Tyz=0, Szz=-q0 (pressure pushing down)
    M = T[3:6, 0:3]; rhs = np.array([0.0, 0.0, -q0])
    Y0 = np.zeros(6); Y0[:3] = np.linalg.solve(M, rhs)
    Tz = transfer(E, rho, bnds, p, q, 0.0, nu, nsub, z_stop=z_out)
    return Tz @ Y0          # amplitudes [U,V,W,Txz,Tyz,Szz] at z_out

def exact3d_freq(E, rho, bnds, a, b, nu=NU, nsub=40, m=1, n=1, w_guess=None):
    p, q = m*np.pi/a, n*np.pi/b
    def f(om):
        T = transfer(E, rho, bnds, p, q, om*om, nu, nsub)
        return np.linalg.det(T[3:6, 0:3])
    w0 = w_guess
    lo, hi = 0.05*w0, 3.0*w0
    xs = np.linspace(lo, hi, 300); fs = [f(x) for x in xs]
    for i in range(len(xs) - 1):
        if np.sign(fs[i]) != np.sign(fs[i+1]):
            return brentq(f, xs[i], xs[i+1], xtol=1e-10*w0, rtol=1e-12)
    raise RuntimeError("no root bracketed")

# ---------------------------------------------------------------- FSDT / CLPT Navier
def section(E, rho, bnds, nu=NU, ng=40):
    xg, wg = np.polynomial.legendre.leggauss(ng)
    A = B = D = As = I0 = I1 = I2 = 0.0
    for za, zb in zip(bnds[:-1], bnds[1:]):
        for x, w in zip(xg, wg):
            z = 0.5*(za + zb) + 0.5*(zb - za)*x; dz = 0.5*(zb - za)*w
            Q = E(z)/(1 - nu**2); G = E(z)/(2*(1 + nu)); r = rho(z)
            A += Q*dz; B += Q*z*dz; D += Q*z*z*dz; As += G*dz; I0 += r*dz; I1 += r*z*dz; I2 += r*z*z*dz
    return dict(A=A, B=B, D=D, As=As, I0=I0, I1=I1, I2=I2)

def fsdt_navier(E, rho, bnds, a, b, q0=1.0, nu=NU, k=5/6, m=1, n=1, rotary=True, clpt=False):
    s = section(E, rho, bnds, nu); A, B, D, As = s["A"], s["B"], s["D"], k*s["As"]
    al, be = m*np.pi/a, n*np.pi/b
    # dofs u, v, w, phx, phy ; isotropic per lamina so A_ij = A*[1,nu;nu,1], A66 = A(1-nu)/2
    A11, A12, A66 = A, nu*A, A*(1 - nu)/2; B11, B12, B66 = B, nu*B, B*(1 - nu)/2; D11, D12, D66 = D, nu*D, D*(1 - nu)/2
    K = np.zeros((5, 5)); M = np.zeros((5, 5))
    K[0, 0] = A11*al**2 + A66*be**2; K[0, 1] = (A12 + A66)*al*be; K[0, 3] = B11*al**2 + B66*be**2; K[0, 4] = (B12 + B66)*al*be
    K[1, 1] = A66*al**2 + A11*be**2; K[1, 3] = (B12 + B66)*al*be; K[1, 4] = B66*al**2 + B11*be**2
    K[2, 2] = As*(al**2 + be**2); K[2, 3] = As*al; K[2, 4] = As*be
    K[3, 3] = D11*al**2 + D66*be**2 + As; K[3, 4] = (D12 + D66)*al*be
    K[4, 4] = D66*al**2 + D11*be**2 + As
    K = np.triu(K) + np.triu(K, 1).T
    I0, I1, I2 = s["I0"], s["I1"], s["I2"]
    M[0, 0] = M[1, 1] = M[2, 2] = I0; M[0, 3] = M[3, 0] = M[1, 4] = M[4, 1] = I1
    M[3, 3] = M[4, 4] = I2 if rotary else 1e-30
    if clpt:   # penalise shear: very stiff As
        return fsdt_navier(E, rho, bnds, a, b, q0, nu, k=1e6, m=m, n=n, rotary=rotary)
    F = np.array([0, 0, q0, 0, 0.0])
    x = np.linalg.solve(K, F)
    ev = np.linalg.eigvals(np.linalg.solve(M, K)); om = np.sqrt(np.sort(ev.real[ev.real > 0])[0])
    return dict(w=x[2], omega=om, sec=s)

def shear_stiffness_equilibrium(E, bnds, nu=NU, ng=40):
    """Energy-consistent (equilibrium) transverse shear stiffness about the neutral surface z0=B/A
    (correct cumulative shear-flow integration; split-invariant)."""
    s = section(E, lambda z: 1.0, bnds, nu, ng); A, B, D = s["A"], s["B"], s["D"]; z0 = B/A; Deff = D - B*B/A
    xg, wg = np.polynomial.legendre.leggauss(ng)
    # cumulative F(z) = int_{-h/2}^{z} Q(t)(t - z0) dt, evaluated by nested Gauss per sub-interval
    pts, wts = [], []
    for za, zb in zip(bnds[:-1], bnds[1:]):
        for x, w in zip(xg, wg):
            pts.append(0.5*(za + zb) + 0.5*(zb - za)*x); wts.append(0.5*(zb - za)*w)
    pts, wts = np.array(pts), np.array(wts)
    order = np.argsort(pts); pts, wts = pts[order], wts[order]
    U = 0.0
    for z, w in zip(pts, wts):
        # F(z) by Gauss over [-h/2, z] respecting interfaces
        F = 0.0
        for za, zb in zip(bnds[:-1], bnds[1:]):
            if za >= z: break
            zt = min(zb, z)
            for x2, w2 in zip(xg, wg):
                t = 0.5*(za + zt) + 0.5*(zt - za)*x2
                F += 0.5*(zt - za)*w2*E(t)/(1 - nu**2)*(t - z0)
        U += w*F*F/(E(z)/(2*(1 + nu)))
    return Deff**2/U

def fsdt_navier_Seq(E, rho, bnds, a, b, q0=1.0, nu=NU, m=1, n=1):
    s = section(E, rho, bnds, nu); Seq = shear_stiffness_equilibrium(E, bnds, nu, 16)
    k_eff = Seq/s["As"]
    return fsdt_navier(E, rho, bnds, a, b, q0, nu, k=k_eff, m=m, n=n)
