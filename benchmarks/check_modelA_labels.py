# usage: python check_modelA_labels.py <repo>/results/15_modelA_fine24_dataset.csv
import numpy as np, pandas as pd, sys
import fgm_sandwich_exact as fx
d=pd.read_csv(sys.argv[1]); d=d[(d.d_hole_mm==0)&(d.BC=="SSSS")]
rows=[]
for _,r in d.iterrows():
    a,b,h=r.a_mm/1e3,r.b_mm/1e3,r.h_mm/1e3; tc=r.t_core_mm/1e3; z1,z2=-tc/2,tc/2; Ec=r.e_core_mpa*1e6
    E=lambda z: 70e9 if (z<z1 or z>z2) else Ec; rho=lambda z: 2707.0 if (z<z1 or z>z2) else 940.0
    nu_of=lambda z: 0.3 if (z<z1 or z>z2) else 0.4
    bn=[-h/2,z1,z2,h/2]
    # 3D with layer-wise nu: patch _Amat via closure (nu enters only through lam, mu)
    orig=fx._Amat
    fx._Amat=lambda z,E_,rho_,nu,p,q,om2: orig(z,E_,rho_,nu_of(z),p,q,om2)
    fs=fx.fsdt_navier(E,rho,bn,a,b)   # k=5/6, nu=0.3 everywhere (approx; for guess only)
    try: f3=fx.exact3d_freq(E,rho,bn,a,b,w_guess=fs["omega"],nsub=2)/2/np.pi
    except Exception:
        f3=np.nan
    q0=500.0/(a*b); w3=0.0; wt=0.0; wb=0.0
    for m in range(1,12,2):
        for n in range(1,12,2):
            qmn=16*q0/(np.pi**2*m*n); s=np.sin(m*np.pi/2)*np.sin(n*np.pi/2)
            T=fx.transfer(E,rho,bn,m*np.pi/a,n*np.pi/b,0,0.3,2); Y0=np.zeros(6); Y0[:3]=np.linalg.solve(T[3:6,:3],[0,0,-qmn])
            w3+=(fx.transfer(E,rho,bn,m*np.pi/a,n*np.pi/b,0,0.3,2,z_stop=0.0)@Y0)[2]*s
            wt+=(T@Y0)[2]*s; wb+=Y0[2]*s
    fx._Amat=orig
    rows.append(dict(min_ab_h=round(min(a,b)/h,1),cf=r.core_frac,Ec_MPa=r.e_core_mpa,f1_ANSYS=r.f1_Hz,f1_3D=round(f3,1),df1_pct=round(100*(r.f1_Hz/f3-1),2),
                     w_ANSYS_um=round(r.w_max_mm*1e3,2),w_3D_mid_um=round(abs(w3)*1e6,2),dw_pct=round(100*(r.w_max_mm*1e-3/abs(w3)-1),2),w_3D_top_um=round(abs(wt)*1e6,2),w_3D_bot_um=round(abs(wb)*1e6,2)))
out=pd.DataFrame(rows).sort_values("min_ab_h"); print(out.to_string(index=False)); out.to_csv("repo_modelA_intact_SSSS_vs_exact3D.csv",index=False)
