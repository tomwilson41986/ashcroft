import sys; from lib import *; import lightgbm as lgb
arm=sys.argv[1]; X=pd.read_parquet('feat.parquet'); K=pd.read_pickle('rat_keys.pkl'); R=np.load('rat_best.npy'); K['rat']=R[:,0]; K['ratw']=R[:,1]; X=X.merge(K,on=['market_id','selection_id'],how='left',validate='1:1')
X['g']=pd.factorize(X.market_id)[0]; X=X.sort_values(['date','g']).reset_index(drop=True); X['g']=pd.factorize(X.g)[0]
raw=['last_raw','mean3_raw','mean5_raw','mean10_raw','best5_raw','wmean3_raw','last_mrank','mean3_mrank','last_won','wins','wins5','wr_now','ae_all_now','ae5_now','track_wins','track_runs','days','n','trend_raw','first']
rob=['rat','ratw','wmean3_rel','best5_rel','trend_rel','vol5','wr_k15','ae_ratio_k2','track_ae_k5','days_log','n','first']
base=['n_field','race_no']
rel=dict(raw=['last_raw','mean3_raw','best5_raw','wmean3_raw','wr_now','ae_all_now','ae5_now','days','mean3_mrank','n'],rob=['rat','wmean3_rel','best5_rel','wr_k15','ae_ratio_k2','days_log','n','ratw'])
use={'raw':(raw,rel['raw']),'robust':(rob,rel['rob']),'both':(list(dict.fromkeys(raw+rob)),list(dict.fromkeys(rel['raw']+rel['rob'])))}[arm]
m=X.groupby('g'); fe=base+list(use[0])
for f in use[1]:
    X['c_'+f]=X[f]-m[f].transform('mean'); X['r_'+f]=m[f].rank(pct=True); fe+=['c_'+f,'r_'+f]
if arm!='raw':
    X['x_top']=m['rat'].transform('max')-X.rat; X['x_sd']=m['rat'].transform('std'); X['x_lse']=X.rat-lse(X.rat.fillna(0).to_numpy(),X.g.to_numpy())[X.g.to_numpy()]; fe+=['x_top','x_sd','x_lse']
A=X[fe].astype('float32').to_numpy(); y=X.p_norm.to_numpy(); g=X.g.to_numpy(); out=np.full(len(X),np.nan)
P0=dict(learning_rate=.06,num_leaves=31,min_data_in_leaf=300,feature_fraction=.6,bagging_fraction=.8,bagging_freq=1,lambda_l2=5,verbose=-1,seed=42,num_threads=int(sys.argv[2]))
imp=0
for a,b in [('2025-07-01','2026-01-01'),('2026-01-01','2026-07-01'),('2026-07-01','2027-01-01')]:
    tr=((X.date>='2024-04-01')&(X.date<pd.Timestamp(a)-pd.Timedelta(days=1))).to_numpy(); te=((X.date>=a)&(X.date<b)).to_numpy(); gt=pd.factorize(g[tr])[0]; yt=y[tr]
    def obj(z,ds): p=np.exp(logp(z,gt)); return p-yt,np.maximum(p*(1-p),1e-4)
    bst=lgb.train({**P0,'objective':obj},lgb.Dataset(A[tr],yt),num_boost_round=250); out[te]=logp(bst.predict(A[te]),pd.factorize(g[te])[0]); imp=imp+bst.feature_importance('gain')
np.save(f'gbm_{arm}.npy',out); X[['market_id','selection_id']].to_pickle('gbm_keys.pkl'); print(arm,len(fe),pd.Series(imp/imp.sum(),index=fe).sort_values(ascending=False).head(12).round(3).to_dict())
