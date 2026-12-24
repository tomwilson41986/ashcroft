"""Rebuild M0-style horse-history features on the 547k OOS rows, with robust variants, all strictly prior-day."""
import sys; from lib import *
sys.path.insert(0,'.')
from betfair_prices import normalise_horse as nh
d=pd.read_parquet(P); d['date']=pd.to_datetime(d.meeting_date); d['k']=d.horse.map(nh)
d['n']=d.groupby('market_id').k.transform('size'); d['lpn']=np.log(d.p_norm); d['rel']=d.lpn+np.log(d.n); d['ae']=d.won-d.p_norm
d['mr']=d.groupby('market_id').p_norm.rank(ascending=False)/d.n
d=d.sort_values(['k','date','market_id']).reset_index(drop=True); gap=d.groupby('k').date.diff().dt.days; d['h']=(gap.isna()|(gap>1500)).cumsum(); h=d.h; G=d.groupby('h')
d['days']=G.date.diff().dt.days; d['N']=G.cumcount().astype(float)
def L(c,i): return G[c].shift(i)
lag={c:[L(c,i) for i in range(1,11)] for c in ('lpn','rel','won','ae','mr','p_norm')}
def mean(c,k): return pd.concat(lag[c][:k],axis=1).mean(axis=1)
def best(c,k): return pd.concat(lag[c][:k],axis=1).max(axis=1)
def wm(c,ws):
    a=pd.concat(lag[c][:len(ws)],axis=1).to_numpy(); w=np.where(np.isnan(a),0,np.array(ws)); s=w.sum(1); return pd.Series(np.where(s>0,(np.nan_to_num(a)*w).sum(1)/np.where(s>0,s,1),np.nan),index=d.index)
F={}
for nm,c in (('raw','lpn'),('rel','rel')):
    F[f'last_{nm}']=lag[c][0]; F[f'mean3_{nm}']=mean(c,3); F[f'mean5_{nm}']=mean(c,5); F[f'mean10_{nm}']=mean(c,10); F[f'best5_{nm}']=best(c,5); F[f'wmean3_{nm}']=wm(c,[3,2,1])
F['last_mrank']=lag['mr'][0]; F['mean3_mrank']=mean('mr',3); F['last_won']=lag['won'][0]
csum=lambda c:(G[c].cumsum()-d[c]); W=csum('won'); E_=csum('p_norm')
F['wins']=W; F['wins5']=pd.concat(lag['won'][:5],axis=1).sum(axis=1); F['wr_now']=(W+.1)/(d.N+1); F['wr_k5']=(W+.125*5)/(d.N+5); F['wr_k15']=(W+.125*15)/(d.N+15)
F['ae_all_now']=csum('ae'); F['ae5_now']=pd.concat(lag['ae'][:5],axis=1).sum(axis=1)
for k in (1,2,4): F[f'ae_ratio_k{k}']=np.log((W+k)/(E_+k))
sc=np.sqrt((G['p_norm'].cumsum()-d.p_norm)); 
v=(d.p_norm*(1-d.p_norm)); V=v.groupby(h).cumsum()-v; F['ae_z']=csum('ae')/np.sqrt(V+1)
tr=d.groupby(['h','track']); F['track_wins']=tr.won.cumsum()-d.won; F['track_runs']=tr.cumcount().astype(float)
ta=tr.ae.cumsum()-d.ae; F['track_ae_k5']=ta/(F['track_runs']+5)
F['days']=d.days; F['days_log']=np.log1p(d.days); F['layoff60']=(d.days>=60).astype(float); F['days_gt120']=(d.days>=120).astype(float); F['quick14']=(d.days<14).astype(float); F['n']=d.N; F['first']=(d.N==0).astype(float); F['trend_raw']=F['last_raw']-F['mean5_raw']; F['trend_rel']=F['last_rel']-F['mean5_rel']
sd=pd.concat(lag['rel'][:5],axis=1).std(axis=1); F['vol5']=sd
# --- market rating: the past price restated for the strength of the field it was set in (day by day, prior ratings only)
o=d.sort_values(['date','market_id']); idx=o.index.to_numpy(); hid=pd.factorize(o.h)[0]; mid=pd.factorize(o.market_id)[0]; lp=o.lpn.to_numpy(); dt=(o.date-o.date.min()).dt.days.to_numpy()
def rating(tau,k0,prior=0.0,half=365.):
    nH=hid.max()+1; S=np.zeros(nH); Wt=np.zeros(nH); last=np.zeros(nH); out=np.full(len(o),np.nan); wt=np.zeros(len(o))
    days=np.flatnonzero(np.r_[True,dt[1:]!=dt[:-1]]); ends=np.r_[days[1:],len(dt)]
    for a,b in zip(days,ends):
        H=hid[a:b]; M=mid[a:b]-mid[a]; t=dt[a]; dec=np.exp(-np.log(2)*(t-last[H])/half); s=S[H]*dec; w=Wt[H]*dec; r=(s+prior*k0)/(w+k0); out[a:b]=r; wt[a:b]=w
        nm=M.max()+1; cw=w/(w+k0)+.05; x=lp[a:b]; mr=np.bincount(M,cw*r,nm)/np.bincount(M,cw,nm); ml=np.bincount(M,cw*x,nm)/np.bincount(M,cw,nm); perf=x-ml[M]+mr[M]
        ok=~np.isnan(perf); S[H[ok]]=s[ok]*tau+perf[ok]; Wt[H[ok]]=w[ok]*tau+1; last[H[ok]]=t
    r=pd.Series(np.nan,index=d.index); r.loc[idx]=out; q=pd.Series(0.,index=d.index); q.loc[idx]=wt; return r,q
for tau in (.6,.75,.88):
    for k0 in (.5,1.5):
        F[f'mktrating_t{tau}_k{k0}'],qq=rating(tau,k0)
F['rating_weight']=qq
X=pd.DataFrame(F); X['market_id']=d.market_id; X['selection_id']=d.selection_id; X['date']=d.date; X['won']=d.won; X['p_norm']=d.p_norm; X['p_tom']=d.p_tom_blind; X['p_m0']=d.p_m0; X['n_field']=d.n; X['track']=d.track; X['race_no']=d.race_no
X.to_parquet('feat.parquet'); print(X.shape, X.date.min(),X.date.max())
