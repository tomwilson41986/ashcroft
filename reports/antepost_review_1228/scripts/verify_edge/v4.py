"""(1) is the one positive cell (EV>=0.10, price<=20) stable over seeds; (2) laying back every horse at the recorded lay: does reversing the trade pay; (3) fills at horse-mean ratio; (4) power."""
import numpy as np, pandas as pd, pickle, warnings; warnings.filterwarnings('ignore')
B='review/'
exec(open(B+'verify_edge/v2.py').read().split('S={')[0])
net=lambda x:np.where(x>0,x*.98,x)
L=pd.read_parquet(B+'edge/live.parquet').reset_index(drop=True); a=pickle.load(open(B+'edge/seeds.pkl','rb')); K={'b0':.995,'b1':.987,'b2':.976,'b3':.952,'b4':.944,'b5':.714}; k=L.band.map(K).values
print('EV>=0.10, A<=20, by LightGBM seed (edge reviewer folds, lognormal)')
al=a+[{q:np.mean([x[q] for x in a],0) for q in('pr','pv','mu')}]
for i,x in enumerate(al):
    e=x['pr']*net(L.A*k*np.exp(-x['mu']+L.sd**2/2)-1)-(1-x['pr']-x['pv']); d=L[(e>.1)&(L.A<=20)].sort_values('days_out',ascending=False).drop_duplicates(['market_id','selection_id']); v=np.where(d.y=='ran',net(d.A*k[d.index]/d.bsp-1),np.where(d.y=='void',0,-1.)); print(' seed' if i<5 else ' average',i,bt(v,d.market_id.values))
# (2) lay every live horse at measured lay (median lay1/LTP), backed at SP if it runs, d7-d60; per GBP1 lay stake; no selection
M={'b0':1.10,'b1':1.09,'b2':1.18,'b3':1.30,'b4':1.55}
for b,n in zip(M,('1-3','3-5','5-10','10-20','20-50')):
    d=L[(L.band==b)&L.days_out.between(7,60)]; f=lambda m:np.where(d.y=='ran',net(1-d.A*m/d.bsp),np.where(d.y=='void',0,.98)); print('LAY every horse',n,'at LTP',bt(f(1.),d.market_id.values),'| at recorded median lay',bt(f(M[b]),d.market_id.values))
bts=pd.read_parquet(B+'verify_edge/v2_bets.parquet'); m=np.array([.962,.992,.95,.894])[np.searchsorted([3,5,10],bts.A)]
v=np.where(bts.y=='ran',net(bts.A*m/bts.bsp-1),np.where(bts.y=='void',0,-1.)); print('improved/improved cap20 th0, horse-mean back ratio',bt(v,bts.market_id.values))
g=bts.groupby('market_id').v.agg(['sum','size']); se=np.std(g['sum']-g['size']*bts.v.mean(),ddof=1)*np.sqrt(len(g))/g['size'].sum(); print('SE of return',round(se,4),'over 1.5 years; years for a true 5% at one-sided 5%/80% power',round(1.5*(2.487*se/.05)**2,1))
