"""Expected prize of each pick style against the REAL entrants' picks on saved boards, outcomes simulated from a
win model and payoff model fitted on 2,485 HRN races. Luck of the actual results does not enter."""
import csv,glob,re,sys,html as H; from lib import *; from bs4 import BeautifulSoup
from concurrent.futures import ProcessPoolExecutor
W='scratch/wc/contests/data/'; R='scratch/raw/'
x=pd.read_pickle('pts.pkl'); x['l']=np.log(x.ml_decimal); g=x.g.to_numpy(); won=(x.hw>0).to_numpy(); one=np.bincount(g,won); x=x[(one==1)[g]].copy(); x['g']=pd.factorize(x.g)[0]; g=x.g.to_numpy()
XX=np.column_stack([x.l,x.l**2]); bw,sew=clogit(XX,g,(x.hw>0).to_numpy()); x['p']=np.exp(logp(XX@bw,g))
def reg(y,Z): c,_,_,_=np.linalg.lstsq(Z,y,rcond=None); return c,(y-Z@c).std()
Zf=lambda l:np.column_stack([np.ones(len(l)),l,l**2]); a=x[x.hw>0]; cw,sw=reg(np.log(a.hw),Zf(a.l.to_numpy())); a2=x[(x.hp>0)]; cp,sp=reg(np.log(a2.hp),Zf(a2.l.to_numpy()))
SL={'TAMPA':'tampa-bay-downs','DELTA':'delta-downs','PARX':'parx-racing','TURFWAY':'turfway-park'}
SC={'TAM':'tampa-bay-downs','DED':'delta-downs','PRX':'parx-racing','TP':'turfway-park','MVR':'mahoning-valley','TUP':'turf-paradise','GP':'gulfstream-park','FG':'fair-grounds','BEL':'belmont-park','CT':'charles-town','PEN':'penn-national','RP':'remington-park','LRL':'laurel-park','LRC':'los-alamitos','OP':'oaklawn-park','FL':'finger-lakes','MNR':'mountaineer','HOU':'sam-houston','WO':'woodbine','ZIA':'zia-park'}
KN=np.log(np.array([1.9,3.1,4.35,6.1,9.,13.6,18.5,31.])); KV0=np.array([.955,.897,.941,1.053,1.136,1.075,.95,.75]); KV=KV0
sc_=lambda l:np.interp(l,KN,KV)
races={k:v.sort_values('ml_decimal') for k,v in x.groupby(['slug','race_date','race'])}
def parse(f):
    s=BeautifulSoup(open(f,encoding='utf-8').read(),'html.parser'); sel=s.find('option',selected=True); c=' '.join(sel.get_text().split()); tab=s.find('table',id='leaderboard'); txt=' '.join(s.get_text(' ').split())
    pz=[float(b.replace(',','')) for _,b in re.findall(r'(\d+)(?:st|nd|rd|th): \$([\d,]+\.\d\d)',txt)]; m=re.search(r'Final Prizes \((\d+) Entries\)',txt) or re.search(r'\((\d+) Entries\)',txt)
    rk=[' '.join(d.get_text().split()) for d in tab.select('#leaderboard-events > div')]; P=[[' '.join(d.get_text().split()).upper() for d in tr.select('.picks > div')] for tr in tab.find_all('tr',class_='entry')]
    return c,pz,int(m.group(1)) if m else len(P),[(h.split()[0],int(h.split()[1])) for h in rk],P
SELR={(r['date'],r['contest']):float(r['fee']) for r in csv.DictReader(open('scratch/sel_all.csv'))}
def lines(day):
    o={}
    for r in csv.DictReader(open(W+f'parsed/scores_{day}.csv')):
        q=re.match(r'#(\w+)',r.get('played') or '')
        if q: o.setdefault(r['line'],{})[(r['track'],int(r['race']))]=q.group(1)
    return o
def one(f,S=6000):
    day='2026-'+f.split('ht_lb_')[1][:2]+'-'+f.split('ht_lb_')[1][2:4]; c,pz,n,rk,P=parse(f); fee=SELR.get((day,c)); rng=np.random.default_rng(abs(hash(c))%2**32 if False else len(c)*7919+int(day[-2:]))
    if not fee or not pz or n>len(P)+2: return dict(c=c,skip=f'field {n} shown {len(P)} fee {fee}')
    low='LOW CAP' in c.upper(); wc,pc=(26.,14.) if low else (42.,22.); L=lines(day); tot=np.zeros((S,len(P))); ours={}; nr=0; ml=[]
    for j,(t,r) in enumerate(rk):
        d=races.get((SC.get(t,t),day,r)); 
        if d is None: continue
        nr+=1; p=d.p.to_numpy(); l=d.l.to_numpy(); pg=d.program.tolist(); k=len(p); ix={q:i for i,q in enumerate(pg)}
        u=rng.gumbel(size=(S,k))+np.log(p); w1=u.argmax(1); u2=rng.gumbel(size=(S,k))+.85*np.log(p); u2[np.arange(S),w1]=-9e9; w2=u2.argmax(1); e=rng.normal(size=(S,2)); Z=Zf(l); q_=sc_(l)
        wp=np.minimum(np.exp(Z[w1]@cw+sw*e[:,0]),wc); f1=np.minimum(np.maximum(np.exp(Z[w1]@cp+sp*(.6*e[:,0]+.8*e[:,1])),2.1),pc); f2=np.minimum(np.maximum(np.exp(Z[w2]@cp+sp*e[:,1]),2.1),pc)
        pts=np.zeros((S,k)); pts[np.arange(S),w1]=(wp+f1)*q_[w1]; pts[np.arange(S),w2]=f2*q_[w2]
        for i,pk in enumerate(P):
            h=ix.get(pk[j],0) if j<len(pk) else 0; tot[:,i]+=pts[:,h]; 
        ml.append([d.ml.to_numpy()[ix.get(pk[j],0)] for pk in P if j<len(pk)])
        odds=d.ml.to_numpy(); st={f'near {v}-1':int(np.abs(np.log(odds)-np.log(v)).argmin()) for v in (2,3,4,5,6,8,10,12,15,20)}; st|={f'ML rank {q}':min(q-1,k-1) for q in (1,2,3,4,5)}
        ep=(p*np.minimum(np.exp(Z@cw+sw**2/2),wc)); st['alt: rank1/near 10-1']=st['ML rank 1'] if nr%2 else st['near 10-1']; st['alt: near 4-1/near 12-1']=st['near 4-1'] if nr%2 else st['near 12-1']
        for kk in (1,2,3): st[f'chalk + {kk} at 12-1']=st['near 12-1'] if j%max(1,len(rk)//kk)==0 and j//max(1,len(rk)//kk)<kk else st['ML rank 1']
        for q in L: st['line '+q]=ix.get(L[q].get((t,r)),0)
        for a_,i in st.items(): ours.setdefault(a_,np.zeros(S)); ours[a_]+=pts[:,i]
        for q in range(4): ours.setdefault(f'rand{q}',np.zeros(S)); ours[f'rand{q}']+=pts[:,rng.integers(0,k)]
    if nr<max(3,.7*len(rk)): return dict(c=c,skip=f'races held {nr}/{len(rk)}')
    pzv=np.r_[np.array(pz)*(n+1)/n,np.zeros(n+3)]; res={}
    def prize(v,T): ab=(T>v[:,None]+1e-9).sum(1); ti=(np.abs(T-v[:,None])<=1e-9).sum(1); return pzv[np.minimum(ab+(rng.random(S)*(ti+1)).astype(int),len(pzv)-1)]
    for a_,v in ours.items(): q=prize(v,tot); res[a_]=(q.mean(),(q>0).mean(),v.mean(),v.std())
    fld=[prize(tot[:,i],np.delete(tot,i,1)).mean() for i in range(len(P))]
    return dict(c=c,day=day,fee=fee,n=n,nr=nr,res=res,field_prize=np.mean(fld),field_pts=tot.mean(),field_sd=tot.std(0).mean(),win=tot.max(1).mean(),med=np.median(tot,1).mean(),field_ml=np.median(np.concatenate(ml)),best=np.max(fld),pool=sum(pz))
if __name__=='__main__':
    print('win model coef',bw,'win payoff',cw,sw,'place',cp,sp); fs=sorted(glob.glob(R+'ht_lb_12*/lb_*.html'))
    with ProcessPoolExecutor(3) as ex: O=list(ex.map(one,fs))
    import pickle; pickle.dump(O,open('sim2.pkl','wb')); ok=[o for o in O if 'res' in o]; print('boards',len(O),'used',len(ok),'skipped',pd.Series([o['skip'] for o in O if 'skip' in o]).str.split().str[0].value_counts().to_dict())
    keys=sorted(set().union(*[o['res'] for o in ok])); rows=[]
    grp={'all':ok,'field<=10':[o for o in ok if o['n']<=10],'11-20':[o for o in ok if 10<o['n']<=20],'21-50':[o for o in ok if o['n']>20],'$175':[o for o in ok if o['fee']==175]}
    for k in keys:
        r={'line':k}; 
        for nm,z in grp.items():
            z=[o for o in z if k in o['res']]; r[nm]=np.mean([o['res'][k][0]/o['fee'] for o in z])-1 if z else np.nan
        z=[o for o in ok if k in o['res']]; r['pts/race']=np.mean([o['res'][k][2]/o['nr'] for o in z]); r['sd']=np.mean([o['res'][k][3] for o in z]); r['cash']=np.mean([o['res'][k][1] for o in z]); rows.append(r)
    t=pd.DataFrame(rows); print({k:len(v) for k,v in grp.items()}); print(t.round(3).sort_values('all',ascending=False).to_string()); 
    for nm,z in grp.items(): print(nm,'actual field mean ROI',np.round(np.mean([o['field_prize']/o['fee'] for o in z])-1,3),'pts/race',np.round(np.mean([o['field_pts']/o['nr'] for o in z]),3),'sd',np.round(np.mean([o['field_sd'] for o in z]),1),'median ML of picks',np.median([o['field_ml'] for o in z]),'sim winner score',np.round(np.mean([o['win'] for o in z]),1),'sim median entry',np.round(np.mean([o['med'] for o in z]),1),'best entrant ROI',np.round(np.mean([o['best']/o['fee'] for o in z])-1,2))
