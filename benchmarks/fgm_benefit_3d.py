"""What does grading buy? Exact 3D through-thickness stresses (SS, sinusoidal q0 on top, a/h=10) for the
abrupt Al/Al2O3 bi-layer (cf=0) vs graded cores. Reports in-plane stress jumps at material interfaces,
peak ceramic tension, peak transverse shear and centre deflection."""
import numpy as np, pandas as pd
from fgm_sandwich_exact import *
def through_thickness(E,rho,bn,a,b,q0=1.0,nz=801):
    p,q=np.pi/a,np.pi/b; T=transfer(E,rho,bn,p,q,0,NU,40); Y0=np.zeros(6); Y0[:3]=np.linalg.solve(T[3:6,:3],[0,0,-q0])
    zs=np.linspace(bn[0],bn[-1],nz); out=[]
    for z in zs:
        Y=transfer(E,rho,bn,p,q,0,NU,40,z_stop=z)@Y0 if z>bn[0] else Y0
        Ez=E(min(max(z,bn[0]+1e-12),bn[-1]-1e-12)); lam=Ez*NU/((1+NU)*(1-2*NU)); mu=Ez/(2*(1+NU)); c=lam+2*mu
        Wp=(Y[5]+lam*(p*Y[0]+q*Y[1]))/c; sxx=-c*p*Y[0]-lam*q*Y[1]+lam*Wp
        out.append((z,sxx,Y[3],Y[5],Y[2]))
    return np.array(out)
rows=[]
h=1.0;a=b=10.0
for cf,n in [(0.0,0),(0.6,0.5),(0.6,1),(0.6,2),(0.6,5),(0.8,1),(0.8,2)]:
    rf=(1-cf)/2; Vc,bn=profile_fgm_core(h,rf,cf,rf,n) if cf>0 else (lambda z:0.0 if z<0 else 1.0, [-0.5,0.0,0.5])
    E,rho=props(Vc); tt=through_thickness(E,rho,bn,a,b)
    z,sxx,txz,szz,w=tt.T
    # jumps of sxx at interfaces: evaluate just below/above each internal boundary
    jumps=[]
    for zi in bn[1:-1]:
        lo=np.argmin(np.abs(z-(zi-1e-3))); hi=np.argmin(np.abs(z-(zi+1e-3))); jumps.append(abs(sxx[hi]-sxx[lo]))
    s=section(E,rho,bn)
    rows.append(dict(core_frac=cf,n=n,areal_mass_rel=round(s["I0"]/1.0,1),max_sxx_jump=round(max(jumps),2),
                     max_tension_top_ceramic=round(sxx[z>bn[-2]].max() if True else 0,2),max_abs_sxx=round(np.abs(sxx).max(),2),
                     max_txz=round(np.abs(txz).max(),3),w_centre=round(abs(w[len(w)//2])*380e9*10*h**3/a**4,4)))
df=pd.DataFrame(rows); print("Stresses normalised by q0 (sinusoidal amplitude), a/h=10; w normalised 10 Ec h^3 w/(q0 a^4)")
print(df.to_string(index=False)); df.to_csv("fgm_benefit_interface_stress_3D.csv",index=False)
