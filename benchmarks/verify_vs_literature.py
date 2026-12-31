import numpy as np, sys
from fgm_sandwich_exact import *
# 1) Homogeneous isotropic: Srinivas et al. 3D exact, a/h=10, nu=0.3 -> omega*h*sqrt(rho/G)=0.0932 (m=n=1)
h=0.01; a=b=0.1
E=lambda z:70e9; rho=lambda z:2707.0; bn=[-h/2,h/2]
om=exact3d_freq(E,rho,bn,a,b,w_guess=fsdt_navier(E,rho,bn,a,b)["omega"])
G=70e9/2.6; print("Srinivas homogeneous a/h=10: 3D omega_bar =",round(om*h*np.sqrt(2707/G),5),"(published 0.0932)")
# 2) Li et al. 2008 3D, Type 'FGM faces / ceramic core', via Natarajan&Ganapathi Table 8 (Omega=omega a^2/h sqrt(rho0/E0))
RHO_AL=float(sys.argv[1]) if len(sys.argv)>1 else 2707.0
li={ (5,'111',0):1.6771,(5,'111',0.5):1.4218,(5,'111',1):1.2777,(5,'111',5):0.9980,
     (5,'121',0.5):1.4694,(5,'121',1):1.3534,(5,'121',5):1.1190,(5,'221',0.5):1.4454,(5,'221',1):1.3143,(5,'221',5):1.0561,
     (10,'111',0):1.8268,(10,'111',0.5):1.5213,(10,'111',1):1.3552,(10,'111',5):1.0453,
     (10,'121',0.5):1.5767,(10,'121',1):1.4414,(10,'121',5):1.1757,(10,'221',0.5):1.5493,(10,'221',1):1.3976,(10,'221',5):1.1098,
     (100,'111',0):1.8883,(100,'111',5):1.0631,(100,'121',5):1.1970,(100,'221',5):1.1302}
fsdt_tab={(10,'111',0):1.8242,(10,'111',0.5):1.5168,(10,'111',1):1.3506,(10,'111',5):1.0418,(5,'111',0):1.6689,(5,'111',5):0.9860,(5,'221',5):1.0444}
rows=[]
for (ah,sch,n),ref in li.items():
    h=1.0; a=b=ah*h; r=[int(c) for c in sch]
    Vc,bn=profile_fgm_faces(h,*r,n); E,rho=props(Vc,{"E":70e9,"rho":RHO_AL},CER)
    fs=fsdt_navier(E,rho,bn,a,b); Om=lambda w: w*a*a/h*np.sqrt(1/1e9)
    om3=exact3d_freq(E,rho,bn,a,b,w_guess=fs["omega"],nsub=40)
    rows.append((ah,sch,n,ref,Om(om3),100*(Om(om3)/ref-1),Om(fs["omega"]),fsdt_tab.get((ah,sch,n),np.nan)))
print(f"{'a/h':>4} {'sch':>4} {'n':>4} {'Li3D':>7} {'my3D':>8} {'err%':>7} {'myFSDT':>7} {'pubFSDT':>7}")
for r_ in rows: print(f"{r_[0]:>4} {r_[1]:>4} {r_[2]:>4} {r_[3]:7.4f} {r_[4]:8.4f} {r_[5]:+7.3f} {r_[6]:7.4f} {r_[7]:7.4f}")
