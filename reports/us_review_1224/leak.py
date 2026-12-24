import sys; sys.argv=['x']; exec(open('rat.py').read().split("if __name__")[0])
kw=dict(tau=.6,k0=.1,half=120.,cap=4.,debut=0.,c=0.,res=0.); a,q=rating(**kw); print('matches saved',np.allclose(a,np.load('rat_best.npy')[:,0]))
rng=np.random.default_rng(3)
for D in ('2025-03-14','2025-09-12','2026-06-12','2026-11-20'):
    f=(o.date>=D).to_numpy(); sv=lp.copy(); lp[f]=rng.permutation(lp[f]); b,_=rating(**kw); day=(o.date==D).to_numpy(); print(D,'rows',day.sum(),'max move on the day when it and all later prices are scrambled',np.abs(a[day]-b[day]).max()); lp[:]=sv
