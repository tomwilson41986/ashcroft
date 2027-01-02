"""Books: independent entry/exit cost and size; capacity; NRNB expected value from quote ratio x panel-wide value; quote concentration."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
B='review/'; D=B+'data/'
b=pd.read_parquet(D+'antepost_phase0/recorded_books.parquet'); c=pd.read_parquet(D+'antepost_phase0/recorded_catalogue.parquet')
c=c[c.market_type=='ANTEPOST_WIN'].sort_values('recorded_utc').drop_duplicates('market_id',keep='last').set_index('market_id')
b['mst']=pd.to_datetime(b.market_id.map(c.market_start_utc),utc=True); b['ctry']=b.market_id.map(c.country); b['pu']=pd.to_datetime(b.polled_utc,utc=True); b['do']=(b.mst-b.pu).dt.total_seconds()/86400
for x in('last_traded','back1','lay1','back1_size','lay1_size','market_total_matched','back2','back2_size','back3','back3_size'): b[x]=pd.to_numeric(b[x],errors='coerce')
b=b[b.ctry.isin(['GB','IE'])]; print('GB/IE recorded markets',b.market_id.nunique(),'days',b.day.nunique(),b.day.min(),b.day.max())
a=b[(b.status=='OPEN')&(b.runner_status=='ACTIVE')&(b.last_traded>=1.01)].copy(); a['band']=pd.cut(a.last_traded,[1,3,5,10,20,50,1001],labels=['1-3','3-5','5-10','10-20','20-50','50+']); a['H']=a.market_id+a.selection_id.astype(str)
a['hl']=(a.lay1<1000); a['hb']=a.back1>1.01
def tab(q):
    r=[]
    for k,g in q.groupby('band',observed=True):
        h=g[g.hb]; l=g[g.hl]; hm=(h.back1/h.last_traded).groupby(h.H).mean(); lm=(l.lay1/l.last_traded).groupby(l.H).mean(); r.append(dict(band=k,rows=len(g),horses=g.H.nunique(),mk=g.market_id.nunique(),back_med=(h.back1/h.last_traded).median(),back_horse_mean=hm.mean(),has_lay=g.hl.mean(),lay_med=(l.lay1/l.last_traded).median(),lay_horse_mean=lm.mean(),b1size=h.back1_size.median(),l1size=l.lay1_size.median()))
    return pd.DataFrame(r).round(3).to_string(index=False)
print('entry 3-60d');print(tab(a[a.do.between(3,60)])); print('14-60d');print(tab(a[a.do.between(14,60)])); print('exit 2.3-14d');print(tab(a[a.do.between(2.3,14)]))
m=b.sort_values('pu').drop_duplicates(['market_id','day'],keep='last'); m['inc']=m.groupby('market_id').market_total_matched.diff().clip(lower=0); m['do2']=m.do
yr=365/81; print('matched increase total',m.inc.sum().round(),'annualised',(m.inc.sum()*yr).round(),'60-14d',(m[m.do.between(14,60)].inc.sum()*yr).round(),'60-3d',(m[m.do.between(2.3,60)].inc.sum()*yr).round())
s=m[m.do.between(2.3,60)].groupby('market_id').inc.sum().sort_values(ascending=False); print('top3 share in 60-3d',(s.head(3).sum()/s.sum()).round(3),len(s))
x=a[a.hb&a.do.between(3,60)&(a.last_traded<=20)]; dep=x.back1_size+np.where(x.back2>=.95*x.back1,x.back2_size,0)+np.where(x.back3>=.95*x.back1,x.back3_size,0); print('A<=20 3-60d: back1 size median',x.back1_size.median(),'within 5% median',np.median(dep))
# ---- NRNB: quote ratio x panel value
p=pd.read_parquet(D+'antepost_turnup/turnup_panel.parquet'); p=p[(p.race_date<='2025-12-31')&(p.has_price==1)&(p.marked_out==0)].copy(); p['A']=np.exp(p.log_ltp); mk=pd.read_parquet(D+'antepost_phase0/historic_markets.parquet').set_index('market_id'); nm=p.market_id.map(mk.market_name); p=p[~nm.str.contains('w/o|to be placed',case=False)]
p['v']=np.where(p.y=='ran',p.A*.98/(p.bsp-.02),np.nan); 
print('A<=20 d30-60 value if ran: all',p[(p.A>3)&(p.A<=20)&p.days_out.between(30,60)].v.agg(['mean','median','size']).round(3).to_dict(),' LTP under 2 days old',p[(p.A>3)&(p.A<=20)&p.days_out.between(30,60)&(p.age<2)].v.agg(['mean','median','size']).round(3).to_dict())
q=pd.read_csv(B+'external/bookmaker_vs_betfair.csv'); n=q[q.terms=='N']; print('NRNB quotes by race',n.groupby(['race','year']).size().to_dict(),'distinct horse-race-date',len(n))
bnd=lambda A:pd.cut(A,[1,3,5,10,20,50,1e9],labels=False)
p['bk']=bnd(p.A); ref=p.groupby(['mark','bk']).agg(v=('v','mean'),pr=('y',lambda s:(s=='ran').mean())); 
for nme,z in(('NRNB quotes',n),('NRNB quotes LTP<=20',n[n.ltp<=20]),('NRNB quotes LTP<=20, LTP under 3 days old',n[(n.ltp<=20)&(n.age<3)])):
    z=z.assign(bk=bnd(z.ltp)); k=ref.reindex(list(zip(z.mark,z.bk))); e=k.pr.values*(z.ratio.values*k.v.values-1); u,i=np.unique(z.market_id,return_inverse=True); r=np.random.default_rng(1).integers(0,len(u),(4000,len(u))); S=np.bincount(i,e); C=np.bincount(i); bs=S[r].sum(1)/C[r].sum(1); real=z.nrnb_sp.values; S2=np.bincount(i,real); b2=S2[r].sum(1)/C[r].sum(1)
    print(nme,len(z),len(u),'expected (panel band means x quoted ratio) %.3f [%.3f,%.3f]'%(e.mean(),*np.quantile(bs,[.05,.95])),'realised form a %.3f [%.3f,%.3f]'%(real.mean(),*np.quantile(b2,[.05,.95])))
o=n.groupby('market_id')[['nrnb_sp','nrnb_ap_lay']].agg(['sum','size']); print('form b without Turners 2024',round(n[~((n.race=='Turners Novices Chase')&(n.year==2024))].nrnb_ap_lay.mean(),3),'form a',round(n[~((n.race=='Turners Novices Chase')&(n.year==2024))].nrnb_sp.mean(),3),'n',(~((n.race=='Turners Novices Chase')&(n.year==2024))).sum())
