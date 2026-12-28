"""Each feature on its own: held-out winner gain over the field-size null, and beside Tom; weighted error proxy corr."""
from lib import *
X=pd.read_parquet('feat.parquet'); X['g']=pd.factorize(X.market_id)[0]; ok=(X.groupby('g').won.transform('sum')==1)&(X.date>='2025-01-01'); X=X[ok].copy()
X['g']=pd.factorize(X.g)[0]; trn=(X.date<'2025-10-01').to_numpy(); tst=~trn; w=X.won.to_numpy(); g=X.g.to_numpy(); T=np.log(X.p_tom).to_numpy(); B=np.log(X.p_norm).to_numpy()
gt=pd.factorize(g[trn])[0]; ge=pd.factorize(g[tst])[0]; print('fit races',gt.max()+1,'test races',ge.max()+1)
null=wll(np.log(1/X.n_field.to_numpy())[tst],w[tst]); bT,_=clogit(T[trn][:,None],gt,w[trn]); tom=wll(logp(T[tst]*bT[0],ge),w[tst]); bB,_=clogit(B[trn][:,None],gt,w[trn]); bsp=wll(logp(B[tst]*bB[0],ge),w[tst])
rows=[]
for f in [c for c in X.columns if c not in('market_id','selection_id','date','won','p_norm','p_tom','p_m0','n_field','track','race_no','g')]:
    x=X[f].to_numpy(float); na=np.isnan(x); med=np.nanmedian(x[trn]); s=np.nanstd(x[trn]) or 1; z=np.where(na,0,(x-np.nanmean(x[trn]))/s); z=np.clip(z,-6,6); cols=np.column_stack([z,na.astype(float)]) if na.mean()>.001 else z[:,None]
    def go(base):
        C=cols if base is None else np.column_stack([base,cols]); b,se=clogit(C[trn],gt,w[trn],ridge=1); return wll(logp(C[tst]@b,ge),w[tst]),b,se
    a,b1,_=go(None); t,b2,s2=go(T); p,b3,s3=go(B); m1=(null-a); m2=tom-t; m3=bsp-p; se=lambda v:v.std()/np.sqrt(len(v)); 
    rows.append((f,na.mean(),m1.mean()*1000,m2.mean()*1000,m2.mean()/se(m2),b2[1]/s2[1],m3.mean()*1000,m3.mean()/se(m3),b3[1]/s3[1]))
r=pd.DataFrame(rows,columns=['feature','nan','alone_mnats','beside_tom_mnats','t','z_fit','beside_bsp_mnats','t_b','z_fit_b']); r.to_csv('ev.csv',index=False); print(r.round(3).to_string())
