"""Regularization-focused tuning on Train CV; optional original E0–E5 preprocessing."""
import argparse
from models.candidates import get_candidates
from models.experiments import run_experiments
from models.extension_common import OPTIONS, load_split, fingerprint, cv_for, new_run, run_candidates, complete


def improved_candidates(spec,X,y,quick=False):
    # Original tree pipelines unchanged. Search spaces below are NEW proposed configurations.
    original={c.name:c for c in get_candidates(spec,X,y,quick=quick,**OPTIONS)}
    spaces={
      'LightGBM': {'model__learning_rate':[.02,.05,.08], 'model__num_leaves':[7,15,31], 'model__max_depth':[3,5,7], 'model__min_child_samples':[30,60,100], 'model__subsample':[.7,.9], 'model__colsample_bytree':[.5,.8], 'model__reg_alpha':[0,.5,2], 'model__reg_lambda':[2,10,30]},
      'XGBoost': {'model__max_depth':[2,3,4,5], 'model__learning_rate':[.02,.05,.08], 'model__subsample':[.7,.9], 'model__colsample_bytree':[.5,.8], 'model__min_child_weight':[5,10,20], 'model__reg_alpha':[0,.1,1], 'model__reg_lambda':[5,15,30], 'model__gamma':[0,.05,.2]},
      'CatBoost': {'model__depth':[3,4,5,6], 'model__learning_rate':[.02,.05,.08], 'model__l2_leaf_reg':[5,10,25,50], 'model__random_strength':[.5,1.,2.], 'model__bagging_temperature':[0.,1.,2.]},
    }
    missing=set(spaces)-set(original)
    if missing: raise RuntimeError(f'Missing libraries for {sorted(missing)}; use your existing working venv')
    cands=[]
    for name,grid in spaces.items():
        c=original[name]; c.param_grid=grid; c.group='improved'
        if name=='CatBoost': c.estimator.set_params(model__bootstrap_type='Bayesian')
        cands.append(c)
    return cands


def main():
    p=argparse.ArgumentParser(); p.add_argument('--jobs',type=int,default=2); p.add_argument('--quick',action='store_true'); p.add_argument('--preprocessing-only',action='store_true'); a=p.parse_args()
    spec,table,Xtr,Xte,ytr,yte=load_split(); cv=cv_for(a.quick)
    if a.preprocessing_only:
        out=new_run('ket_qua_tien_xu_ly',a.quick)
        # Original function uses n_jobs=-1 internally; --jobs does not limit E0–E5.
        exp=run_experiments(spec,Xtr,ytr,cv,a.quick)
        exp.to_csv(out/'experiments_E0_E5.csv',index=False)
        complete(out,{**fingerprint(table,Xtr,Xte),'stage':'preprocessing','best_scaler':exp.attrs.get('best_scaler'),'use_description':exp.attrs.get('use_description')},a.quick)
        print(exp.to_string(index=False)); return
    out=new_run('ket_qua_cai_tien',a.quick)
    results=run_candidates(improved_candidates(spec,Xtr,ytr,a.quick),Xtr,ytr,cv,out,a.jobs,a.quick,balanced=True,random_search=True)
    complete(out,{**fingerprint(table,Xtr,Xte),'stage':'improved','refit_rule':'within 0.005 of best CV R2; within 0.002 MAE of best near-R2; smallest absolute train-CV gap','failed':results.loc[results.status.ne('ok'),'model'].tolist()},a.quick)
    print(results[['model','status','cv_r2_mean','cv_mae_mean','overfit_gap_r2']].to_string(index=False))

if __name__=='__main__': main()
