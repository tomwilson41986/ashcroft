"""A quick paired reading of two walk-forward runs (a few seconds; scripts/compare_oos_runs.py is the one of record).

    python scripts/compare_quick.py base.csv variant.csv

Error mean|log(price / BSP)|, race cross-entropy against the BSP book (x1000) and Brier skill, 90% intervals by resampling races,
seed 7, with the error by fold and code. Negative error and cross-entropy favour the variant.
"""
import sys

import numpy as np
import pandas as pd
K=['race_date','race_time','track','horse_name']
def load(p): return pd.read_csv(p,usecols=K+['predicted_bfsp','bfsp','won','fold_idx','race_code'],engine='pyarrow').drop_duplicates(K)
def compare(b,v,n=1000):
    w=load(b).merge(load(v)[K+['predicted_bfsp']],on=K,suffixes=('_b','_v'),validate='one_to_one'); w=w[w.bfsp>1]
    g=pd.factorize(w.race_date.astype(str)+w.race_time.astype(str)+w.track)[0]; G=g.max()+1; lb=np.log(w.bfsp.to_numpy())
    e=[np.abs(np.log(w[c].to_numpy())-lb) for c in('predicted_bfsp_b','predicted_bfsp_v')]
    nz=lambda p:(1/p)/np.bincount(g,1/p,G)[g]
    q=nz(w.bfsp.to_numpy()); pb,pv=(nz(w[c].to_numpy()) for c in('predicted_bfsp_b','predicted_bfsp_v')); won=w.won.astype(float).to_numpy()
    S=lambda x:np.bincount(g,x,G); I=np.random.default_rng(7).integers(0,G,(n,G),dtype=np.int32)
    def r(a,b):
        a,b=S(a),S(b); z=a[I].sum(1)/b[I].sum(1); return f'{a.sum()/b.sum():+.5f} ({np.quantile(z,.05):+.5f} to {np.quantile(z,.95):+.5f})'
    one=np.ones(len(w)); d=e[1]-e[0]
    ce=S(q*(np.log(pb)-np.log(pv)))*1e3; z=ce[I].mean(1)
    print(f'{len(w):,} runners, error {e[0].mean():.4f} -> {e[1].mean():.4f}: {r(d,one)}; CE x1000 {ce.mean():+.2f} ({np.quantile(z,.05):+.2f} to {np.quantile(z,.95):+.2f}); Brier skill {r((pb-won)**2-(pv-won)**2,(q-won)**2)}')
    print('   folds',w.assign(d=d).groupby('fold_idx').d.mean().round(4).to_dict(),'code',w.assign(d=d).groupby('race_code').d.mean().round(4).to_dict())
if __name__=='__main__': compare(*sys.argv[1:3])
