import sys; from lib import *; import lightgbm as lgb
X=pd.read_parquet('feat.parquet'); K=pd.read_pickle('rat_keys.pkl'); R=np.load('rat_best.npy'); K['rat']=R[:,0]; K['ratw']=R[:,1]; X=X.merge(K,on=['market_id','selection_id']).merge(pd.read_pickle('rat2.pkl'),on=['market_id','selection_id'])
X['g']=pd.factorize(X.market_id)[0]; X=X.sort_values(['date','g']).reset_index(drop=True); X['g']=pd.factorize(X.g)[0]; m=X.groupby('g'); G_={}
def cr(f): X['c_'+f]=X[f]-m[f].transform('mean'); X['r_'+f]=m[f].rank(pct=True); return [f,'c_'+f,'r_'+f]
G_['rating']=cr('rat')+cr('ratw'); g=X.g.to_numpy(); X['x_top']=m['rat'].transform('max')-X.rat; X['x_sd']=m['rat'].transform('std'); X['x_lse']=X.rat-lse(X.rat.to_numpy(),g)[g]; G_['rating']+=['x_top','x_sd','x_lse']
G_['windows']=cr('wmean3_rel')+cr('best5_rel')+['trend_rel','vol5']; G_['win/AE']=cr('wr_k15')+cr('ae_ratio_k2'); G_['track']=['track_ae_k5']; G_['days']=cr('days_log'); G_['runs']=cr('n')+['first']; base=['n_field','race_no']
G_['extra']=cr('fast')+cr('slow')+cr('resr')
core=['rating','windows','win/AE','track','days','runs']
arms={'full':core,**{'less '+k:[z for z in core if z!=k] for k in core},'full + fast/slow/result ratings':core+['extra']}
tr=((X.date>='2024-04-01')&(X.date<'2025-12-31')).to_numpy(); te=(X.date>='2026-01-01').to_numpy(); y=X.p_norm.to_numpy(); gt=pd.factorize(g[tr])[0]; ge=pd.factorize(g[te])[0]; w=X.won.to_numpy(); one=np.bincount(ge,w[te])==1
T=np.log(X.p_tom.to_numpy()); from concurrent.futures import ProcessPoolExecutor
def run(a):
    fe=base+[f for k in arms[a] for f in G_[k]]; A=X[fe].astype('float32').to_numpy()
    def obj(z,ds): p=np.exp(logp(z,gt)); return p-y[tr],np.maximum(p*(1-p),1e-4)
    b=lgb.train(dict(learning_rate=.08,num_leaves=31,min_data_in_leaf=300,feature_fraction=.6,bagging_fraction=.8,bagging_freq=1,lambda_l2=5,verbose=-1,seed=42,num_threads=1,objective=obj),lgb.Dataset(A[tr],y[tr]),num_boost_round=150); return a,logp(b.predict(A[te]),ge)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex: r=dict(ex.map(run,list(arms)))
    k=one[ge]; gk=pd.factorize(ge[k])[0]; wt=w[te][k]; L={a:wll(v[k],wt) for a,v in r.items()}; F=L['full']; print('test races',len(F))
    for a,v in L.items(): print(f'{a:34s} ll {v.mean():.5f}  change v full {np.round(np.array(boot(v-F,400))*1000,2)} mnats')
    np.save('abl_full.npy',r['full + fast/slow/result ratings'])
