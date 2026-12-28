import sqlite3,re,sys
from lib import *
sys.path.insert(0,'.')
from betfair_prices import normalise_horse as nh
C={'Aqueduct':'AQU','Belmont Park':'BEL','Charles Town':'CT','Churchill Downs':'CD','Del Mar':'DMR','Delta Downs':'DED','Fair Grounds':'FG','Finger Lakes':'FL','Gulfstream Park':'GP','Laurel Park':'LRL','Los Alamitos':'LRC','Mahoning Valley':'MVR','Mountaineer Park':'MNR','Oaklawn Park':'OP','Penn National':'PEN','Philadelphia':'PRX','Remington Park':'RP','Sam Houston':'HOU','Tampa Bay Downs':'TAM','Turf Paradise':'TUP','Turfway Park':'TP','Woodbine':'WO','Zia Park':'ZIA','Santa Anita Park':'SA'}
c=sqlite3.connect('scratch/feed.sqlite')
e=pd.read_sql("select * from entries",c)
e['track_code']=e.slug; e['k']=e.horse.map(nh); e['pri']=(e.kind=='morning').astype(int); e=e.sort_values('pri').drop_duplicates(['race_date','track_code','race','k'],keep='last')
d=load(); mp=pd.read_csv('./us/hrn_track_map.csv',comment='#'); c0,c1=mp.columns[:2]; mp=dict(zip(mp[c0].str.lower(),mp[c1])); d['track_code']=d.track.str.lower().map(mp); d['k']=d.horse.map(nh); q=d[(d.date>='2026-11-18')&d.track_code.notna()]
m=q.merge(e[['race_date','track_code','race','k','ml_decimal','last_speed','pp','jockey','trainer','program','scratched','kind']],left_on=['meeting_date','track_code','race_no','k'],right_on=['race_date','track_code','race','k'],how='left')
print('tom rows from 18 Nov',len(q),'races',q.g.nunique(),'with ML',m.ml_decimal.notna().sum()); ok=m.ml_decimal.notna().groupby(m.g).transform('all'); m=m[ok].copy(); print('whole races',m.g.nunique(),m.date.min(),m.date.max(),m.kind.value_counts().to_dict())
m['g']=pd.factorize(m.g)[0]; g=m.g.to_numpy(); w=m.won.to_numpy(); m['lml']=np.log(1/m.ml_decimal); m['T']=np.log(m.p_tom_blind); m['B']=np.log(m.p_norm)
sp=pd.to_numeric(m.last_speed,errors='coerce').astype(float); mu=sp.groupby(m.g).transform('mean'); sd=sp.groupby(m.g).transform('std',ddof=0); m['sz']=((sp-mu)/sd.replace(0,np.nan)).fillna(0); m['snone']=sp.isna().astype(float)
m.to_pickle('ml.pkl'); print('speed figure share',sp.notna().mean())
def rep(n,x): print(f'{n:30s} ll {x.mean():.4f}')
for n,z in {'uniform':m.B*0,'BSP':m.B,'Tom':m['T'],'ML':m.lml}.items(): rep(n,wll(logp(z.to_numpy(),g),w))
# cross-validated by date (5 day-block folds)
days=np.array(sorted(m.meeting_date.unique())); fo=dict(zip(days,np.arange(len(days))%5)); fv=m.meeting_date.map(fo).to_numpy()
def cv(cols):
    o=np.full(len(m),np.nan); X=m[cols].to_numpy()
    for k in range(5):
        tr=fv!=k; te=~tr; b,_=clogit(X[tr],pd.factorize(g[tr])[0],w[tr],ridge=1); o[te]=logp(X[te]@b,pd.factorize(g[te])[0])
    b,se=clogit(X,g,w,ridge=1); return wll(o,w),b,b/se
base,_,_=cv(['T'])
for n,cs in {'Tom':['T'],'ML':['lml'],'Tom+ML':['T','lml'],'Tom+ML+speed':['T','lml','sz','snone'],'speed only':['sz','snone'],'BSP':['B'],'BSP+ML':['B','lml'],'BSP+Tom+ML':['B','T','lml'],'BSP+speed':['B','sz','snone']}.items():
    x,b,z=cv(cs); ref=base if 'BSP' not in n else bb if n!='BSP' else x
    if n=='BSP': bb=x
    mm,lo,hi=boot(x-ref); print(f'{n:16s} ll {x.mean():.4f} vs ref {mm*1000:+.1f} mnats [{lo*1000:+.1f},{hi*1000:+.1f}] coef {np.round(b,2)} z {np.round(z,1)}')
m['pm']=np.exp(logp(m.lml.to_numpy(),g)); err=lambda p:(m.p_norm*np.abs(np.log(p)-m.B)).sum()/m.g.nunique()
print('weighted err vs BSP: Tom',err(m.p_tom_blind),'ML',err(m.pm))
