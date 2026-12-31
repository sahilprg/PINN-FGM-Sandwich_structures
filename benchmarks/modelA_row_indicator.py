# usage: python modelA_row_indicator.py <repo_root>
import numpy as np, pandas as pd
import fgm_sandwich_exact as fx
orig=fx._Amat
import sys; REPO=sys.argv[1] if len(sys.argv)>1 else '.'; d=pd.read_csv(REPO+'/results/15_modelA_fine24_dataset.csv')
t=pd.read_csv(REPO+'/results/vv_phase_u13_audit/ModelA_validity_tagged_u13.csv')
out=[]
for i,r in d.iterrows():
    a,b,h=r.a_mm,r.b_mm,r.h_mm; tc=r.t_core_mm; z1,z2=-tc/2,tc/2; Ec=r.e_core_mpa*1e6
    E=lambda z: 70e9 if (z<z1 or z>z2) else Ec; rho=lambda z: 2707.0 if (z<z1 or z>z2) else 940.0
    nu_of=lambda z: 0.3 if (z<z1 or z>z2) else 0.4
    fx._Amat=lambda z,E_,rho_,nu,p,q,om2: orig(z,E_,rho_,nu_of(z),p,q,om2)
    bn=[-h/2,z1,z2,h/2]
    xg,wg=np.polynomial.legendre.leggauss(12);pts=[]
    for za,zb in zip(bn[:-1],bn[1:]):
        for x,w in zip(xg,wg):
            z=0.5*(za+zb)+0.5*(zb-za)*x;nu=nu_of(z);pts.append((z,0.5*(zb-za)*w,E(z)/(1-nu*nu),E(z)/(2*(1+nu))))
    D=sum(dz*q*z*z for z,dz,q,g in pts)
    def F(z):
        s=0
        for za,zb in zip(bn[:-1],bn[1:]):
            if za>=z: break
            zt=min(zb,z); zm=0.5*(za+zt); nu=nu_of(zm); s+=E(zm)/(1-nu*nu)*0.5*(zt*zt-za*za)
        return s
    S=D*D/sum(dz*F(z)**2/g for z,dz,q,g in pts)
    al,be=np.pi/a,np.pi/b
    K=np.array([[S*(al*al+be*be),S*al,S*be],[S*al,D*al*al+D*(1-0.3)/2*be*be+S,D*(1+0.3)/2*al*be],[S*be,D*(1+0.3)/2*al*be,D*be*be+D*(1-0.3)/2*al*al+S]])
    w_f=np.linalg.solve(K,[1,0,0])[0]
    Y=fx.exact3d_bending(E,rho,bn,a,b,1.0,nsub=2,z_out=0.0)
    out.append(100*(abs(w_f)/abs(Y[2])-1))
fx._Amat=orig
t["intactSS_shell_w_modelform_pct"]=out
t.to_csv("modelA_rows_with_shell_modelform_indicator.csv",index=False)
v1=t[t.Validity_Class_Fixed=="V1_Linear_Valid"]
print("Model A rows:",len(t),"| labelled V1:",len(v1))
for thr in [2,5,10,20]:
    print(f"  V1 rows whose intact-SS shell w error > {thr}%: {(v1.intactSS_shell_w_modelform_pct>thr).sum()}  (all rows: {(t.intactSS_shell_w_modelform_pct>thr).sum()})")
print(t.groupby(pd.cut(t.min_ab_over_h,[0,10,15,20,30,60])).intactSS_shell_w_modelform_pct.describe()[['count','50%','max']].round(1))
