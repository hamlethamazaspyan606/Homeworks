"""DS 223 Homework 3. Parametric AFT models fitted by censored maximum likelihood."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_ndtr, expit, gammainc, gammaincc, gammaln
from scipy.stats import chi2, norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
FAMILIES = ['Exponential','Weibull','Log-normal','Log-logistic','Generalized gamma']
NUM = {'age':10,'address':10,'income':10}
CAT = ['region','marital','ed','retire','gender','voice','internet','forward','custcat']

def design(df):
    x=pd.DataFrame(index=df.index); groups={}
    for c,s in NUM.items():
        name=f'{c}_per_{s}'; x[name]=(df[c]-df[c].mean())/s; groups[c]=[name]
    for c in CAT:
        d=pd.get_dummies(df[c],prefix=c,drop_first=True,dtype=float); x=pd.concat([x,d],axis=1); groups[c]=list(d.columns)
    x.insert(0,'Intercept',1.0)
    return x,groups

def log_parts(family, z, extra):
    # z = log(t) - X beta; log density of log(T), log survival.
    if family in ('Exponential','Weibull'):
        sigma=1. if family=='Exponential' else np.exp(extra[0]); w=z/sigma; h=np.exp(np.clip(w,-700,70)); return w-h-np.log(sigma),-h
    sigma=np.exp(extra[0]); w=z/sigma
    if family=='Log-normal': return -0.5*w*w-0.5*np.log(2*np.pi)-np.log(sigma),log_ndtr(-w)
    if family=='Log-logistic': return -np.logaddexp(0,-w)-np.logaddexp(0,w)-np.log(sigma),-np.logaddexp(0,w)
    # Prentice generalized gamma: common sigma and q, hence an AFT model.
    # q=0 is log-normal; q=1 is Weibull. Fit both signs separately.
    q=extra[1]; a=1/q**2; v=q*w; u=a*np.exp(np.clip(v,-700,70))
    logpdf=np.log(abs(q))-np.log(sigma)+a*(np.log(a)+v)-u-gammaln(a)
    sf=gammaincc(a,u) if q>0 else gammainc(a,u)
    return logpdf,np.log(np.maximum(sf,1e-300))

def fit(family,x,t,e,start=None):
    X=np.asarray(x); t=np.asarray(t); e=np.asarray(e).astype(bool); lt=np.log(t); k=X.shape[1]
    def objective(par):
        lf,ls=log_parts(family,lt-X@par[:k],par[k:]); return -np.sum(np.where(e,lf-lt,ls))
    b=np.zeros(k); b[0]=np.log(np.median(t)*2)
    bounds=[(None,None)]*k
    if family!='Exponential': bounds += [(-4,4)]
    if family=='Generalized gamma':
        starts=[(q,[(.025,4) if q>0 else (-4,-.025)]) for q in (.5,-.5,1.5)]
    else: starts=[(None,[])]
    results=[]
    for q,qbounds in starts:
        init=np.r_[b, [] if family=='Exponential' else [0.], [] if q is None else [q]]
        if start is not None and q is None: init=np.array(start)
        r=minimize(objective,init,method='L-BFGS-B',bounds=bounds+qbounds,options={'maxiter':1500,'ftol':1e-12,'gtol':1e-5,'maxls':40}); results.append(r)
    r=min(results,key=lambda r:r.fun)
    if not np.isfinite(r.fun): raise RuntimeError(f'{family} nonfinite likelihood')
    return {'family':family,'par':r.x,'nll':r.fun,'cols':list(x.columns),'converged':bool(r.success),'message':str(r.message),'objective':objective}

def log_surv(model,x,t):
    X=np.asarray(x[model['cols']]); k=X.shape[1]; par=model['par']; t=np.asarray(t)
    z=np.log(np.maximum(t,1e-12))-X@par[:k] if t.ndim<=1 else np.log(np.maximum(t,1e-12))-(X@par[:k])[:,None]
    return log_parts(model['family'],z,par[k:])[1]

def c_index(t,e,score):
    t=np.asarray(t); e=np.asarray(e); score=np.asarray(score)
    i,j=np.where((t[:,None]<t[None,:]) & (e[:,None]==1));
    return np.mean((score[i]>score[j])+0.5*(score[i]==score[j])) if len(i) else np.nan

def comparison_row(model,n,validation_c):
    k=len(model['par']); return {'model':model['family'],'parameters':k,'log_likelihood':-model['nll'],'AIC':2*k+2*model['nll'],'BIC':np.log(n)*k+2*model['nll'],'holdout_c_index':validation_c,'converged':model['converged']}

def km(t,e):
    surv=1.; xs=[0]; ys=[1.]
    for ti in sorted(set(t)):
        surv*=1-np.sum((t==ti)&(e==1))/np.sum(t>=ti); xs.append(ti);ys.append(surv)
    return xs,ys

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--margin',type=float,default=1300); ap.add_argument('--discount',type=float,default=.10); ap.add_argument('--horizon',type=int,default=24); ap.add_argument('--risk-threshold',type=float,default=.30); ap.add_argument('--save-rate',type=float,default=.20); ap.add_argument('--budget-share',type=float,default=.50); args=ap.parse_args()
    if args.margin<0 or args.discount<0 or args.horizon<1 or not all(0<=v<=1 for v in (args.risk_threshold,args.save_rate,args.budget_share)): raise ValueError('Invalid financial or risk assumptions')
    out=ROOT/'output'; img=ROOT/'img'; out.mkdir(exist_ok=True);img.mkdir(exist_ok=True)
    df=pd.read_csv(ROOT/'data/telco.csv'); assert df.ID.is_unique and not df.isna().any().any() and (df.tenure>0).all() and set(df.churn)=={'Yes','No'}
    t=df.tenure.to_numpy(float); e=df.churn.eq('Yes').to_numpy(int); X,groups=design(df)
    # Stratified seeded split, independent of the model selection on the training sample.
    rng=np.random.default_rng(223); test=np.concatenate([rng.permutation(np.flatnonzero(e==v))[:round(np.sum(e==v)*.2)] for v in (0,1)]); train=np.setdiff1d(np.arange(len(df)),test)
    models={}; rows=[]
    for fam in FAMILIES:
        tr=fit(fam,X.iloc[train],t[train],e[train]); val=c_index(t[test],e[test],-np.asarray(X.iloc[test])@tr['par'][:X.shape[1]])
        row=comparison_row(tr,len(train),val); rows.append(row); models[fam]=tr; print(fam,row,flush=True)
    comp=pd.DataFrame(rows).sort_values('AIC'); comp.to_csv(out/'model_comparison.csv',index=False)
    # Choose simplest well-supported family: BIC minimum among converged models within 2 AIC of best;
    # otherwise BIC is a secondary comparison; use held-out discrimination as a diagnostic.
    ok=comp[comp.converged]; short=ok[ok.AIC<=ok.AIC.min()+2]; fam=short.sort_values('BIC').iloc[0].model; print('Selected',fam,flush=True)
    # Compare population-averaged fitted survival with Kaplan-Meier on training data.
    ts=np.arange(1,121)[None,:]; fig,ax=plt.subplots(figsize=(9,5.3)); xx,yy=km(t[train],e[train]); ax.step(xx,yy,where='post',color='black',linestyle='--',label='Kaplan–Meier (training)')
    for m in models.values(): ax.plot(ts.ravel(),np.exp(log_surv(m,X.iloc[train],ts)).mean(axis=0),label=m['family'])
    ax.axvline(max(t[train]),color='gray',linestyle=':',label='End of observed follow-up'); ax.set(xlabel='Months since subscription began',ylabel='Survival probability',title='Parametric AFT survival curves',ylim=(0,1.02));ax.legend(fontsize=8);fig.tight_layout();fig.savefig(img/'survival_curves.png',dpi=160);plt.close(fig)
    # Backward likelihood-ratio selection, dropping entire categorical features (5% exploratory level).
    active=list(groups); m=models[fam]; trace=[]
    while active:
        candidates=[]
        for g in active:
            cols=[c for c in m['cols'] if c not in groups[g]]; reduced=fit(fam,X.iloc[train][cols],t[train],e[train]); stat=max(0,2*(reduced['nll']-m['nll'])); p=chi2.sf(stat,len(groups[g])); candidates.append((p,g,reduced,stat))
        p,g,reduced,stat=max(candidates,key=lambda v:v[0]); trace.append({'step':len(trace)+1,'feature':g,'LR':stat,'p_value':p,'removed':p>.05}); print('selection',g,p,flush=True)
        if p<=.05: break
        active.remove(g);m=reduced
    pd.DataFrame(trace).to_csv(out/'feature_selection.csv',index=False)
    selected_train=m; cols=m['cols']; ctest=c_index(t[test],e[test],-np.asarray(X.iloc[test][cols])@m['par'][:len(cols)])
    # Full-data refit: confirm retained groups are significant in the final sample.
    # The holdout score above is for the training-selected model, not an independent
    # test of this subsequently refitted/selected model.
    final=fit(fam,X[cols],t,e); final_trace=[]
    while active:
        candidates=[]
        for g in active:
            sub=[c for c in final['cols'] if c not in groups[g]]; reduced=fit(fam,X[sub],t,e)
            stat=max(0,2*(reduced['nll']-final['nll'])); candidates.append((chi2.sf(stat,len(groups[g])),g,reduced,stat))
        p,g,reduced,stat=max(candidates,key=lambda v:v[0]); final_trace.append({'feature':g,'LR':stat,'p_value':p,'removed':p>.05})
        if p<=.05: break
        active.remove(g); final=reduced
    pd.DataFrame(final_trace).to_csv(out/'final_feature_check.csv',index=False)
    cols=final['cols']; print('final',active,ctest,final['converged'],flush=True)
    # Finite-difference observed information; post-selection Wald inference is descriptive.
    obj=final['objective']; par=final['par']; from statsmodels.tools.numdiff import approx_hess
    H=approx_hess(par,obj); cov=np.linalg.pinv(H); se=np.sqrt(np.maximum(np.diag(cov),0)); labels=cols+([] if fam=='Exponential' else ['log_sigma'])+(['q'] if fam=='Generalized gamma' else [])
    coeff=pd.DataFrame({'term':labels,'coefficient':par,'std_error':se,'p_value':2*norm.sf(np.abs(par/np.maximum(se,1e-12))),'time_ratio':np.r_[np.exp(par[:len(cols)]),np.full(len(par)-len(cols),np.nan)],'ci_lower':par-1.96*se,'ci_upper':par+1.96*se});coeff.to_csv(out/'final_coefficients.csv',index=False)
    pd.DataFrame([{'family':fam,'training_selected_holdout_c_index':ctest,'AIC_full_refit':2*len(par)+2*final['nll'],'converged':final['converged'],'features':'; '.join(active)}]).to_csv(out/'final_model.csv',index=False)
    saved={'family':fam,'predictor_columns':cols,'parameters':dict(zip(labels,map(float,par))), 'numeric_centers':{c:float(df[c].mean()) for c in NUM},'numeric_scales':NUM,'categorical_levels':{c:sorted(df[c].unique().tolist()) for c in CAT}, 'reference_levels':{c:sorted(df[c].unique().tolist())[0] for c in CAT}}
    (out/'final_model.json').write_text(json.dumps(saved,indent=2)+'\n')
    # Course formula from inception for all rows; conditional remaining CLV only for active customers.
    months=np.arange(1,args.horizon+1)[None,:]; disc=(1+args.discount/12)**np.arange(args.horizon); s=np.exp(log_surv(final,X,months)); clv=args.margin*(s/disc).sum(axis=1)
    base=log_surv(final,X,t); future=np.exp(np.minimum(0,log_surv(final,X,t[:,None]+months)-base[:,None])); remain=args.margin*(future/disc).sum(axis=1); risk=1-np.exp(np.minimum(0,log_surv(final,X,t+12)-base)); live=e==0
    result=df.copy();result['clv_from_start_amd']=clv;result['remaining_clv_amd']=np.where(live,remain,0);result['conditional_12m_churn_risk']=np.where(live,risk,np.nan);result['at_risk']=live&(risk>=args.risk_threshold);result['value_at_risk_amd']=np.where(live,risk*remain,0);result.to_csv(out/'customer_clv.csv',index=False)
    segment=[]
    for f in ['custcat','internet','voice','retire','gender','ed','region','marital','forward']:
        for v,g in result.groupby(f):
            a=g[g.churn=='No'];segment.append({'feature':f,'segment':v,'customers':len(g),'active_customers':len(a),'mean_start_clv_amd':g.clv_from_start_amd.mean(),'mean_remaining_clv_amd':a.remaining_clv_amd.mean(),'total_remaining_clv_amd':a.remaining_clv_amd.sum(),'mean_12m_risk':a.conditional_12m_churn_risk.mean(),'at_risk':a.at_risk.sum()})
    seg=pd.DataFrame(segment);seg.to_csv(out/'segment_clv.csv',index=False)
    target=result[result.at_risk].sort_values('value_at_risk_amd',ascending=False);target.to_csv(out/'retention_targets.csv',index=False)
    # Planning proxy, not causal: fraction of risk-weighted remaining value recoverable by treatment.
    value=target.value_at_risk_amd.sum(); budget=value*args.save_rate*args.budget_share
    pd.DataFrame([{'population':len(df),'active':int(live.sum()),'churned':int(e.sum()),'expected_churn_next_12m':risk[live].sum(),'at_risk_threshold':args.risk_threshold,'at_risk_count':len(target),'at_risk_expected_churn':target.conditional_12m_churn_risk.sum(),'risk_weighted_remaining_clv_amd':value,'assumed_relative_save_rate':args.save_rate,'assumed_budget_share':args.budget_share,'proposed_annual_budget_amd':budget,'mean_start_clv_amd':clv.mean(),'mean_active_remaining_clv_amd':remain[live].mean(),'margin_amd':args.margin,'annual_discount':args.discount,'horizon_months':args.horizon}]).to_csv(out/'retention_budget.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,4.6));ax.hist(clv,bins=28,edgecolor='white');ax.set(title='Estimated 24-month CLV from subscription start' if args.horizon==24 else f'Estimated {args.horizon}-month CLV from subscription start',xlabel='CLV (AMD)',ylabel='Subscribers');fig.tight_layout();fig.savefig(img/'clv_distribution.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.8));sseg=seg[seg.feature=='custcat'].sort_values('mean_remaining_clv_amd');ax.barh(sseg.segment,sseg.mean_remaining_clv_amd);ax.set(title='Mean remaining CLV among active customers',xlabel='CLV (AMD)');fig.tight_layout();fig.savefig(img/'clv_by_segment.png',dpi=160);plt.close(fig)
    print('Outputs generated:',out,flush=True)
if __name__=='__main__': main()
