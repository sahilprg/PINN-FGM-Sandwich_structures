import numpy as np
from fgm_sandwich_exact import *
# Brischetto 2009 JoMMS Table 5 (LM4 ~ quasi-3D reference), wbar = 10 Ec h^3 w(0)/(q0 a^4), skins 0.1h each, core 0.8h
lm4={(4,1):0.7629,(4,5):1.1329,(4,10):1.2244,(100,1):0.6073,(100,5):0.7892,(100,10):0.8077}
for law in ["local","global"]:
    print("core law:",law)
    for (ah,k),ref in lm4.items():
        h=1.0;a=b=ah*h
        Vc,bn=profile_fgm_core(h,1,8,1,k,core_law=law);E,rho=props(Vc)
        Y=exact3d_bending(E,rho,bn,a,b,q0=1.0,z_out=0.0,nsub=60)
        fs=fsdt_navier(E,rho,bn,a,b,q0=1.0)
        wb=lambda w: abs(w)*10*380e9*h**3/a**4
        print(f"  a/h={ah:>3} kappa={k:>2}: LM4={ref:.4f}  my3D={wb(Y[2]):.4f} ({100*(wb(Y[2])/ref-1):+.2f}%)  myFSDT={wb(fs['w']):.4f}")
# homogeneous-core case E=225 GPa
for ah,ref in [(4,0.6511),(100,0.4965)]:
    h=1.0;a=b=ah*h; z1,z2=-0.4,0.4
    E=lambda z: 70e9 if z<z1 else (380e9 if z>z2 else 225e9); rho=lambda z:1.0
    Y=exact3d_bending(E,rho,[-0.5,z1,z2,0.5],a,b); print(f"  homog core a/h={ah}: LM4={ref} my3D={abs(Y[2])*10*380e9/a**4:.4f}")
