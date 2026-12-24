from lib import *
d=load(); print('races',d.g.nunique()); C=.02
d['book']=(1/d.bsp).groupby(d.g).transform('sum'); print('BSP book sum: median',d.groupby('g').book.first().median(), 'mean',d.groupby('g').book.first().mean())
b=[1,2,3,4,6,8,12,20,30,50,100,1001]; k=pd.cut(d.bsp,b)
r=np.random.default_rng(1)
def bt(x,g):
    s=np.bincount(g,x); n=np.bincount(g); keep=n>0; s,n=s[keep],n[keep]; ix=r.integers(0,len(s),(400,len(s))); m=s[ix].sum(1)/n[ix].sum(1); return np.percentile(m,[5,95])
print('BACK £1 / LAY to £1 liability-free stake at BSP, 2% commission on single bet winnings')
for iv in k.cat.categories:
    q=d[k==iv]; bk=np.where(q.won==1,(q.bsp-1)*(1-C),-1); ly=np.where(q.won==1,-(q.bsp-1),1-C); g=pd.factorize(q.g)[0]; lo,hi=bt(bk,g); l2,h2=bt(ly,g)
    ly_=q.assign(x=ly/(q.bsp-1)); 
    yr=q.assign(x=ly).groupby(q.date.dt.year).x.mean().round(3).to_dict()
    print(f'{str(iv):14s} n {len(q):6d} win {q.won.mean():.4f} back {bk.mean():+.3f} [{lo:+.3f},{hi:+.3f}]  lay {ly.mean():+.4f} [{l2:+.3f},{h2:+.3f}] lay/liab {ly.sum()/(q.bsp-1).sum():+.4f} by yr {yr}')
# model agreement inside BSP: back at BSP when tom/bsp ratio bands
d['ratio']=d.p_tom_blind/d.p_norm; rb=pd.cut(d.ratio,[0,.4,.6,.8,.95,1.1,1.3,1.6,2.2,4,100])
s=d[d.scored]; 
print('ratio tom/bsp: A/E on BSP and back/lay ROI'); 
for iv in rb.cat.categories:
    q=s[(rb[s.index]==iv)]; bk=np.where(q.won==1,(q.bsp-1)*(1-C),-1); print(f'{str(iv):12s} n {len(q):6d} A/E {q.won.sum()/q.p_norm.sum():.3f} back {bk.mean():+.3f}')
print('tracks'); print(d.groupby('track').agg(first=('meeting_date','min'),last=('meeting_date','max'),races=('g','nunique')).sort_index().to_string())
