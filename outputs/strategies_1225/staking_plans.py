import os,sys,json; os.chdir('/tmp/claude-0/s/497895850109/scratchpad/lab/chain_pool_run'); sys.path.insert(0,'.')
from money import *
from research import overfit; from desk import trials
N=trials.count_rules([json.loads(x) for x in open('/home/user/ashcroft/reports/research_ledger.jsonl')],'horse_racing')
px=pd.read_csv('it139px.csv',usecols=['v2_mem']).v2_mem.to_numpy(float)
d=pd.DataFrame({'race_date':m.race_date,'race':m.race,'morningwap':m.wap,'morning_vol':0.0,'bsp':m.wap_bsp,'won':m.won>0,'predicted_bfsp':px,'vol':m.wap_vol})[mk]
w=rb.whole_races(d,field=d.groupby('race').size()).sort_values(['race_date','race','predicted_bfsp']).reset_index(drop=True); s=rb.expected_clv_walk_forward(w); s=s[(s.morningwap>1.01)&(s.morningwap<=200)].reset_index(drop=True)
p,ev,r=s.morningwap.to_numpy(float),s.ev.to_numpy(float),s.morningwap.to_numpy(float)/s.bsp.to_numpy(float)-1; day=s.race_date.astype(str).to_numpy(); H1=day<='2025-10-31'
band=np.digitize(p,[2,3,5,8,13,21,34,60,100]); v=np.array([r[H1&(band==b)].var() if (H1&(band==b)).sum()>50 else np.nan for b in range(10)]); v=pd.Series(v).bfill().ffill().to_numpy()[band]
cap=200.; days=np.unique(day); h1=days<='2025-10-31'; di=np.searchsorted(days,day); rc=pd.factorize(s.race)[0]; nr=rc.max()+1; rday=np.zeros(nr,int); rday[rc]=di
raw={'to win 400':400/(p-1),'level':np.ones(len(p)),'by the edge':ev,'to win x edge':ev/(p-1),'edge over variance':ev/v,'root of to win':(p-1)**-.5}
def stakes(k,bar,c):
    q=ev>=bar; x=np.where(q,np.clip(c*raw[k],15,200),0.); x=np.minimum(x,cap); return np.where(x>=2,x,0.)
def net(x): y=np.bincount(rc,x,nr); y-=.02*np.clip(y,0,None); return np.bincount(rday,y,len(days))
base=stakes('to win 400',.03,1.); T=np.bincount(di,base,len(days)); target=T[h1].mean(); won=s.won.to_numpy(); hold=np.where(won,p-1,-1.)
print(f"{len(s):,} runners priced, {len(days)} days ({h1.sum()} and {(~h1).sum()}); today's plan stakes GBP{T[h1].mean():.0f} a day in the first half, {T[~h1].mean():.0f} in the second; {N} rules counted\nvariance of the move to the SP by price band: {np.round(np.unique(v),3)}")
rng=np.random.default_rng(7); n2=(~h1).sum(); W=np.stack([np.bincount(i,minlength=n2) for i in rng.integers(0,n2,(4000,n2))])/n2
b_=net(base*r); dd=lambda x:(np.maximum.accumulate(np.cumsum(x))-np.cumsum(x)).max(); rows=[]
for k in raw:
    for bar in(0,.03,.05,.08,.12):
        lo,hi=1e-3,1e6
        if (k,bar)==('to win 400',.03): c=1.
        else:
            for _ in range(60):
                c=(lo*hi)**.5
                if np.bincount(di,stakes(k,bar,c),len(days))[h1].mean()<target: lo=c
                else: hi=c
        x=stakes(k,bar,c); t=np.bincount(di,x,len(days)); y=net(x*r); z=(y-b_); iv=np.quantile(W@z[~h1],[.05,.95]); D=overfit.dsr_check(z[~h1],N)['dsr']; h=net(x*hold)
        rows.append((k,bar,t[~h1].mean(),y[h1].mean(),y[~h1].mean(),100*y[~h1].sum()/t[~h1].sum(),z[h1].mean(),z[~h1].mean(),*iv,D,y[~h1].std(),y[~h1].min(),dd(y[~h1]),h[~h1].mean(),h[~h1].std(),(x>0).sum()/len(days)))
o=pd.DataFrame(rows,columns='plan bar staked H1 H2 pct dH1 dH2 lo hi dsr sd worst drawdown held held_sd bets'.split()); pd.set_option('display.width',230); print(o.round(3).to_string(index=False)); o.to_csv('/tmp/claude-0/s/497895850109/scratchpad/opt/b.csv',index=False)
print("today's bets, part held to the result (second half): share held, GBP a day, sd, worst day, drawdown")
for f in(0,.25,.5,1.): y=net(base*((1-f)*r+f*hold))[~h1]; print(f"  {f:.2f} {y.mean():8.2f} {y.std():8.2f} {y.min():9.2f} {dd(y):9.2f}")
