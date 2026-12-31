"""Model-form error of SHELL281-equivalent FSDT (equilibrium shear) vs exact 3D for intact SSSS-M Model C plates."""
import numpy as np, pandas as pd
from fgm_sandwich_exact import *
rows=[]
for cf in [0.2,1/3,0.5,0.6,0.8]:
  for n in [0.5,1,2,5,10]:
    for ah in [5,7,10,15,20,40]:
        h=1.0;a=b=ah*h; rc=cf; rf=(1-cf)/2
        Vc,bn=profile_fgm_core(h,rf,rc,rf,n); E,rho=props(Vc)
        s=section(E,rho,bn); k=shear_stiffness_equilibrium(E,bn,ng=10)/s["As"]
        fs=fsdt_navier(E,rho,bn,a,b,k=k); f3=exact3d_freq(E,rho,bn,a,b,w_guess=fs["omega"],nsub=30)
        Y=exact3d_bending(E,rho,bn,a,b,q0=1.0,z_out=0.0,nsub=30)
        rows.append(dict(cf=round(cf,3),n=n,a_h=ah,k_eq=round(k,3),df1_pct=100*(fs["omega"]/f3-1),dw_pct=100*(abs(fs["w"])/abs(Y[2])-1)))
df=pd.DataFrame(rows); df.to_csv("validity_map_modelC_fsdtSeq_vs_3D.csv",index=False)
print(df.pivot_table(index=["cf","n"],columns="a_h",values="df1_pct").round(2).to_string())
print(df.pivot_table(index=["cf","n"],columns="a_h",values="dw_pct").round(2).to_string())
print("max |df1| by a/h:",df.groupby("a_h").df1_pct.apply(lambda s:s.abs().max()).round(2).to_dict())
print("max |dw|  by a/h:",df.groupby("a_h").dw_pct.apply(lambda s:s.abs().max()).round(2).to_dict())
