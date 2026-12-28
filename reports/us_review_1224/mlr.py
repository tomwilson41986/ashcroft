from lib import *
m=pd.read_pickle('ml.pkl'); K=pd.read_pickle('rat_keys.pkl'); R=np.load('rat_best.npy'); K['rat']=R[:,0]; K['deb']=(R[:,1]<.01)*1.; m=m.merge(K,on=['market_id','selection_id'],how='left',validate='1:1'); g=m.g.to_numpy(); w=m.won.to_numpy()
days=np.array(sorted(m.meeting_date.unique())); fo=dict(zip(days,np.arange(len(days))%5)); fv=m.meeting_date.map(fo).to_numpy()
def cv(cols):
    o=np.full(len(m),np.nan); X=m[cols].to_numpy()
    for k in range(5):
        tr=fv!=k; te=~tr; b,_=clogit(X[tr],pd.factorize(g[tr])[0],w[tr],ridge=1); o[te]=logp(X[te]@b,pd.factorize(g[te])[0])
    b,se=clogit(X,g,w,ridge=1); return wll(o,w),b,b/se,o
S={'Tom':['T'],'Tom+rat':['T','rat','deb'],'ML':['lml'],'ML+rat':['lml','rat','deb'],'Tom+ML':['T','lml'],'Tom+ML+spd':['T','lml','sz','snone'],'Tom+ML+rat':['T','lml','rat','deb'],'all':['T','lml','rat','deb','sz','snone'],'BSP':['B'],'BSP+all':['B','T','lml','rat','deb','sz','snone']}
r={k:cv(v) for k,v in S.items()}
for k,(x,b,z,o) in r.items():
    m1=boot(x-r['Tom'][0]); m2=boot(x-r['Tom+ML'][0]); print(f'{k:12s} ll {x.mean():.4f} vs Tom {np.round(np.array(m1)*1000,1)} vs Tom+ML {np.round(np.array(m2)*1000,1)} z {np.round(z,1)}')
print('BSP+all vs BSP',np.round(np.array(boot(r['BSP+all'][0]-r['BSP'][0]))*1000,1))
