from vlib import *
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.linear_model import LogisticRegression
def bll(p,y): p=np.clip(p,1e-6,1-1e-6); return -(y*np.log(p)+(1-y)*np.log(1-p))
def slope(p,y): 
    z=np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6))).reshape(-1,1); return LogisticRegression(C=1e6).fit(z,y).coef_[0,0]
def bfit(tr,va,F=tu.FEATURES,rounds=None):
    pa=dict(tu.LGB_PARAMS,objective="binary"); pa.pop("num_class"); y=lambda d:(d.y=="ran").astype(int)
    if rounds: return lgb.train(pa,lgb.Dataset(tr[F],y(tr)),rounds),rounds
    t=lgb.Dataset(tr[F],y(tr)); b=lgb.train(pa,t,3000,valid_sets=[lgb.Dataset(va[F],y(va),reference=t)],callbacks=[lgb.early_stopping(100,verbose=False)]); return b,b.best_iteration
