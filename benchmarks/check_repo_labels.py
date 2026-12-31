# usage: python check_repo_labels.py <repo>/results/vv_phase_u13_audit/ModelC_validity_tagged_u13.csv
"""Independent check of the repo's intact SSSS ANSYS labels (Model C) with exact 3D and FSDT Navier solutions."""
import numpy as np, pandas as pd, sys
from fgm_sandwich_exact import *
d=pd.read_csv(sys.argv[1]); d=d[(d.d_hole_mm==0)&(d.BC=="SSSS")]
def repo_discrete_profile(h,cf,n):
    """20 midpoint-sampled core sub-layers, exactly like scripts 20/config.build_modelC_layers"""
    t2,t3=-0.5*cf*h,0.5*cf*h; zs=np.linspace(t2,t3,21)
    def Vc(z):
        if z<t2: return 0.0
        if z>t3: return 1.0
        i=min(int((z-t2)/(t3-t2)*20),19); zm=0.5*(zs[i]+zs[i+1]); return 1.0 if n<=0 else ((zm-t2)/(t3-t2))**n
    b=[-h/2]+([t2] if cf<1 else [])+list(zs[1:-1])+([t3] if cf<1 else [])+[h/2]
    b=sorted(set([round(x,15) for x in b])); return Vc,b
rows=[]
for _,r in d.iterrows():
    a,b,h=r.a_mm/1e3,r.b_mm/1e3,r.h_mm/1e3; cf,n=r.core_frac,r.n_grad
    Vc,bn=repo_discrete_profile(h,cf,n); E,rho=props(Vc)
    fs=fsdt_navier(E,rho,bn,a,b); f_fsdt=fs["omega"]/2/np.pi
    f_3d=exact3d_freq(E,rho,bn,a,b,w_guess=fs["omega"],nsub=4)/2/np.pi
    q0=r.Load_N/(a*b)
    wF=w3=0.0
    for m in range(1,32,2):
        for k in range(1,32,2):
            qmn=16*q0/(np.pi**2*m*k); s=np.sin(m*np.pi/2)*np.sin(k*np.pi/2)
            wF+=fsdt_navier(E,rho,bn,a,b,q0=qmn,m=m,n=k)["w"]*s
            if m<=11 and k<=11:
                p_,q_=m*np.pi/a,k*np.pi/b
                T=transfer(E,rho,bn,p_,q_,0,NU,4); Y0=np.zeros(6); Y0[:3]=np.linalg.solve(T[3:6,:3],[0,0,-qmn])
                Tz=transfer(E,rho,bn,p_,q_,0,NU,4,z_stop=0.0); w3+=(Tz@Y0)[2]*s
    rows.append(dict(Config=int(r.Config),cf=cf,n=round(n,3),a=r.a_mm,b=r.b_mm,h=r.h_mm,min_ab_h=round(min(a,b)/h,1),
        f1_ANSYS=r.f1_Hz,f1_FSDT=round(f_fsdt,1),f1_3D=round(f_3d,1),dF_ANSYS_vs_3D=round(100*(r.f1_Hz/f_3d-1),2),dF_FSDT_vs_3D=round(100*(f_fsdt/f_3d-1),2),
        w_ANSYS_um=round(r.w_max_mm*1e3,3),w_FSDT_um=round(abs(wF)*1e6,3),w_3D_um=round(abs(w3)*1e6,3),dW_ANSYS_vs_3D=round(100*(r.w_max_mm*1e-3/abs(w3)-1),2),dW_FSDT_vs_3D=round(100*(abs(wF)/abs(w3)-1),2)))
out=pd.DataFrame(rows); print(out.to_string(index=False)); out.to_csv("repo_intact_SSSS_labels_vs_exact3D.csv",index=False)
