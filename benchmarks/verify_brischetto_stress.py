import numpy as np
from fgm_sandwich_exact import *
lm4={4:{1:(0.6531,-0.3007,0.2345,0.0922),5:(0.4672,-0.1996,0.2026,0.0924),10:(0.3611,-0.1403,0.2124,0.1067)},
     100:{1:(15.784,-8.4968,0.2375,0.0038),5:(12.065,-6.4942,0.2055,0.0037),10:(9.5500,-5.1401,0.2122,0.0042)}}
def stresses(E,rho,bn,a,b,z,q0):
    p,q=np.pi/a,np.pi/b; T=transfer(E,rho,bn,p,q,0,NU,60); Y0=np.zeros(6); Y0[:3]=np.linalg.solve(T[3:6,:3],[0,0,q0])
    Y=transfer(E,rho,bn,p,q,0,NU,60,z_stop=z)@Y0; U,V,W,Txz,Tyz,Szz=Y
    Ez=E(z); lam=Ez*NU/((1+NU)*(1-2*NU)); mu=Ez/(2*(1+NU)); c=lam+2*mu
    Wp=(Szz+lam*(p*U+q*V))/c
    sxx=-c*p*U-lam*q*V+lam*Wp          # x sin(px)sin(qy) -> centre
    sxy=mu*(q*U+p*V)                    # x cos cos -> (0,0)
    return sxx,sxy,Txz,Szz
print(f"{'a/h':>4}{'k':>4} | {'sxx LM4':>9}{'mine':>9} | {'sxy LM4':>9}{'mine':>9} | {'sxz LM4':>8}{'mine':>8} | {'szz LM4':>8}{'mine':>8}")
for ah,dd in lm4.items():
    for k,ref in dd.items():
        h=1.0;a=b=ah*h; Vc,bn=profile_fgm_core(h,1,8,1,k); E,rho=props(Vc)
        sxx,sxy,_,_=stresses(E,rho,bn,a,b,h/3,1.0); _,_,sxz,szz=stresses(E,rho,bn,a,b,0.0,1.0)
        nrm=h/a
        print(f"{ah:>4}{k:>4} | {ref[0]:9.4f}{sxx*nrm:9.4f} | {ref[1]:9.4f}{sxy*nrm:9.4f} | {ref[2]:8.4f}{sxz*nrm:8.4f} | {ref[3]:8.4f}{szz*nrm:8.4f}")
