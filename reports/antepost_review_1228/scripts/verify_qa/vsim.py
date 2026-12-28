from vlib import *
net=lambda x: np.where(x>0,.98*x,x)
def costs():
    b=gb(); s=b[b.act&(b.last_traded>=1.01)].copy(); s["band"]=BI(s.last_traded); two=s[s.back1.notna()&s.real]
    ent=s[s.back1.notna()&s.do.between(14,60)]; ex=two[two.do.between(2.2,14)]; ex_all=s[s.do.between(2.2,14)]
    rows=lambda x,c:[float((x[x.band==i][c]/x[x.band==i].last_traded).median()) for i in range(6)]
    def ph(x,c):
        x=x.assign(q=x[c]/x.last_traded); return [float(x[x.band==i].groupby(["market_id","selection_id"]).q.median().median()) for i in range(6)]
    sp=ev.spread_by_band(B); hs=np.array([sp[f"b{i}"]/2 for i in range(6)])
    return {"code":(1/(1+hs),1+hs),"touch":(np.array(rows(two,"back1")),np.array(rows(two,"lay1"))),
      "window":(np.array(rows(ent,"back1")),np.array(rows(ex,"lay1"))),"windowPH":(np.array(ph(ent,"back1")),np.array(ph(ex,"lay1"))),"zero":(np.ones(6),np.ones(6))}, np.array([ex_all[ex_all.band==i].real.mean() for i in range(6)]), sp
def sim(d,p,x,cost,avail=None,mode="trade",lookahead=True):
    """own trade-out. d: scored panel for the split. avail: lay chance by band, unavailable => settle at SP/lost."""
    kb,kl=cost; E=[60,45,30,21,14]; out=[]
    d=d.sort_values(["market_id","selection_id","days_out"],ascending=[True,True,False])
    for (m,s),g in d.groupby(["market_id","selection_id"],sort=False):
        do=g.days_out.values; pr_=np.where(g.has_price==1,np.exp(g.log_ltp.values),np.nan); mo=g.marked_out.values; pv=g.p_ran.values
        c=[i for i in range(len(g)) if do[i] in E and pr_[i]==pr_[i] and mo[i]==0 and pv[i]>=p]
        if not c: continue
        i=c[0]; a=pr_[i]; A=a*kb[BI(a)]; y=g.y.values[i]; bsp=g.bsp.values[i]
        ex=None; how="none"
        for j in range(i+1,len(g)):
            if mo[j] or pr_[j]!=pr_[j]: how="stuck"; break
            if x is not None and pr_[j]<=a*(1-x): ex=pr_[j]; how="target"; break
            if j==len(g)-1: ex=pr_[j]; how="last"
        settle=0. if y=="void" else (float(net(A/bsp-1)) if y=="ran" else -1.)
        if y=="void": r=0.
        elif mode=="hold" or ex is None: r=settle
        else:
            r=float(net(A/(ex*kl[BI(ex)])-1))
            if avail is not None: q=avail[BI(ex)]; r=q*r+(1-q)*settle
        out.append((m,s,do[i],a,y,how,r,settle,A))
    return pd.DataFrame(out,columns="market_id selection_id mark a y how ret settle A".split())
def S(t): return dict(n=len(t),races=t.market_id.nunique(),roi=round(t.ret.mean(),4),ci=boot(t.ret,t.market_id)) if len(t) else {}
