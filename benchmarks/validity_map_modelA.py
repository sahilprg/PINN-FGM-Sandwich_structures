import numpy as np, pandas as pd
import fgm_sandwich_exact as fx
rows=[]
orig=fx._Amat
for Ec in [250e6,500e6,1000e6]:
  for cf in [0.4,0.6,0.8]:
    for ah in [7,10,15,20,30,50]:
        h=1.0;a=b=ah; z1,z2=-cf/2,cf/2
        E=lambda z: 70e9 if (z<z1 or z>z2) else Ec; rho=lambda z: 2707.0 if (z<z1 or z>z2) else 940.0
        nu_of=lambda z: 0.3 if (z<z1 or z>z2) else 0.4
        fx._Amat=lambda z,E_,rho_,nu,p,q,om2: orig(z,E_,rho_,nu_of(z),p,q,om2)
        bn=[-0.5,z1,z2,0.5]
        # FSDT-Seq (layerwise nu), symmetric section
        xg,wg=np.polynomial.legendre.leggauss(12);pts=[]
        for za,zb in zip(bn[:-1],bn[1:]):
            for x,w in zip(xg,wg):
                z=0.5*(za+zb)+0.5*(zb-za)*x;nu=nu_of(z);pts.append((z,0.5*(zb-za)*w,E(z)/(1-nu*nu),E(z)/(2*(1+nu)),rho(z)))
        pts.sort();D=sum(dz*q*z*z for z,dz,q,g,r in pts);I0=sum(dz*r for z,dz,q,g,r in pts);I2=sum(dz*r*z*z for z,dz,q,g,r in pts)
        # exact cumulative shear flow F(z)=int Q t dt (piecewise analytic)
        def F(z):
            s=0
            for za,zb in zip(bn[:-1],bn[1:]):
                if za>=z: break
                zt=min(zb,z); zm=0.5*(za+zt); nu=nu_of(zm); s+=E(zm)/(1-nu*nu)*0.5*(zt*zt-za*za)
            return s
        U=sum(dz*F(z)**2/g for z,dz,q,g,r in pts); S=D*D/U
        k2=2*(np.pi/a)**2;al=np.pi/a
        K=np.array([[S*k2,S*al,S*al],[S*al,D*k2+S,0],[S*al,0,D*k2+S]]);M=np.diag([I0,I2,I2])
        om_f=np.sqrt(np.min(np.linalg.eigvals(np.linalg.solve(M,K)).real))
        w_f=np.linalg.solve(K,[1,0,0])[0]
        om3=fx.exact3d_freq(E,rho,bn,a,b,w_guess=om_f,nsub=2)
        Y=fx.exact3d_bending(E,rho,bn,a,b,1.0,nsub=2,z_out=0.0)
        rows.append(dict(Ec_MPa=Ec/1e6,cf=cf,a_h=ah,df1=100*(om_f/om3-1),dw=100*(abs(w_f)/abs(Y[2])-1)))
fx._Amat=orig
df=pd.DataFrame(rows);df.to_csv("validity_map_modelA_fsdtSeq_vs_3D.csv",index=False)
print(df.pivot_table(index=["Ec_MPa","cf"],columns="a_h",values="df1").round(1).to_string())
print(df.pivot_table(index=["Ec_MPa","cf"],columns="a_h",values="dw").round(1).to_string())
