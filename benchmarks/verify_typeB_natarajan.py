import numpy as np
from fgm_sandwich_exact import *
# Natarajan & Ganapathi (2012) Table 9, FGM-core sandwich (metal face / graded core / ceramic face), SS, Omega=w a^2/h sqrt(rho0/E0)
tab={ # (a/h, scheme, n): (HSDT13, FSDT)
 (5,'111',0):(1.0893,1.1263),(5,'111',0.5):(1.1511,1.1503),(5,'111',1):(1.1701,1.1642),(5,'111',5):(1.2162,1.2050),
 (5,'121',0.5):(1.1663,1.1660),(5,'121',1):(1.1952,1.1880),(5,'121',5):(1.2712,1.2567),
 (5,'221',0.5):(1.2031,1.1950),(5,'221',1):(1.2421,1.2299),(5,'221',5):(1.3312,1.3173),
 (10,'111',0):(1.2087,1.2225),(10,'111',0.5):(1.2392,1.2394),(10,'111',1):(1.2524,1.2509),(10,'111',5):(1.2935,1.2903),
 (10,'121',0.5):(1.2598,1.2601),(10,'121',1):(1.2806,1.2786),(10,'121',5):(1.3513,1.3469),
 (10,'221',0.5):(1.2865,1.2842),(10,'221',1):(1.3238,1.3201),(10,'221',5):(1.4180,1.4136),
 (100,'111',0):(1.2616,1.2618),(100,'111',1):(1.2854,1.2854),(100,'121',5):(1.3825,1.3825),(100,'221',5):(1.4519,1.4518)}
print(f"{'a/h':>4}{'sch':>5}{'n':>5} | {'pubFSDT':>8}{'myFSDT':>8}{'d%':>7} | {'pubHSDT13':>9}{'my3D':>8}{'HSDT-3D%':>9}{'myFSDT-Seq':>11}")
for (ah,sch,n),(hs,fsd) in tab.items():
    h=1.0;a=b=ah; r=[int(c) for c in sch]; Vc,bn=profile_fgm_core(h,*r,n); E,rho=props(Vc)
    fs=fsdt_navier(E,rho,bn,a,b); s=section(E,rho,bn); k=shear_stiffness_equilibrium(E,bn,ng=10)/s["As"]
    fq=fsdt_navier(E,rho,bn,a,b,k=k)
    om3=exact3d_freq(E,rho,bn,a,b,w_guess=fs["omega"],nsub=40); O=lambda w:w*a*a/h/np.sqrt(1e9)
    print(f"{ah:>4}{sch:>5}{n:>5} | {fsd:8.4f}{O(fs['omega']):8.4f}{100*(O(fs['omega'])/fsd-1):+7.2f} | {hs:9.4f}{O(om3):8.4f}{100*(hs/O(om3)-1):+9.2f}{O(fq['omega']):11.4f}")
