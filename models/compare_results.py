"""Compare old and new CV metrics. Holdout evaluation requires explicit opt-in."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from models.extension_common import ANALYSIS, latest, new_run, complete, load_split, fingerprint, R2_THRESHOLD, MAE_THRESHOLD, OPTIONS


def read_old(base, table, Xte):
    metrics=base/'outputs'/'cv_results_all_models.csv'
    if not metrics.is_file(): raise FileNotFoundError(f'Missing original results: {metrics}. Back up outputs, figures, saved_model first.')
    summary=base/'outputs'/'run_summary.json'
    if not summary.exists(): raise FileNotFoundError(summary)
    old_meta=json.loads(summary.read_text(encoding='utf-8'))
    if old_meta.get('options')!=OPTIONS or old_meta.get('n_holdout')!=len(Xte) or old_meta.get('n_rows')!=len(table):
        raise ValueError('Original run options/size do not match current configuration.')
    pred_path=base/'outputs'/'predictions_holdout_top5.csv'
    old_preds=pd.read_csv(pred_path, dtype={'repo_id':str})
    expected=table.loc[Xte.index,'repo_id'].astype(str).tolist()
    # Check ordered holdout IDs for every old model without using old holdout scores to select.
    for name,g in old_preds.groupby('model',sort=False):
        if g.repo_id.tolist()!=expected: raise ValueError(f'Old holdout IDs mismatch: {name}')
    old=pd.read_csv(metrics); old['variant']='original'; old['source_dir']=str(base)
    old['model_file']=''
    for path in (base/'saved_model').glob('top*_*.joblib'):
        for name in old.model:
            if path.stem.split('_',1)[-1]==name.replace(' ','_'):
                old.loc[old.model.eq(name),'model_file']=str(path.resolve())
    return old


def read_stage(stage, current):
    path=latest(stage)
    if path is None: return None
    meta=json.loads((path/'run_summary.json').read_text(encoding='utf-8'))
    for key in ['features_sha256','manifest_sha256','train_ids_sha256','holdout_ids_sha256','options','target','random_state']:
        if meta.get(key)!=current[key]: raise ValueError(f'{path}: mismatched {key}')
    df=pd.read_csv(path/'cv_results.csv'); df['variant']='slide67' if stage=='ket_qua_slide67' else 'improved'; df['source_dir']=str(path)
    df['model_file']=df.model_file.fillna('').map(lambda x: str((path/x).resolve()) if x else '')
    return df


def main():
    p=argparse.ArgumentParser(); p.add_argument('--baseline',type=Path,default=ANALYSIS/'ket_qua_thuc_nghiem_goc'); p.add_argument('--evaluate-holdout',action='store_true'); a=p.parse_args()
    spec,table,Xtr,Xte,ytr,yte=load_split(); current=fingerprint(table,Xtr,Xte)
    old=read_old(a.baseline,table,Xte); stages=[read_stage(s,current) for s in ['ket_qua_slide67','ket_qua_cai_tien']]
    if stages[0] is None: raise RuntimeError('Run train_slide67 first (official, not --quick).')
    if stages[1] is None: print('[note] no completed official improvement run; comparison is provisional.')
    allrows=pd.concat([old]+[s for s in stages if s is not None],ignore_index=True,sort=False)
    valid=allrows.status.eq('ok') & ~allrows.model.eq('Dummy Mean') & ~allrows.group.eq('diagnostic')
    allrows['abs_gap']=allrows.overfit_gap_r2.abs()
    allrows['selection_score']=(1-allrows.cv_r2_mean)+allrows.cv_mae_mean
    allrows['meets_target']=(allrows.cv_r2_mean>R2_THRESHOLD)&(allrows.cv_mae_mean<MAE_THRESHOLD)
    ranked=allrows[valid].sort_values(['meets_target','selection_score','abs_gap'],ascending=[False,True,True]).copy()
    if ranked.empty: raise RuntimeError('No successful candidates')
    ranked.insert(0,'rank',range(1,len(ranked)+1))
    out=new_run('ket_qua_so_sanh')
    allrows.to_csv(out/'all_cv_results.csv',index=False); ranked.to_csv(out/'ranking_cv.csv',index=False)
    changes=[]
    for _,new in ranked[ranked.variant.eq('improved')].iterrows():
        orig=old[(old.model==new.model)&old.status.eq('ok')]
        if orig.empty: continue
        b=orig.iloc[0]
        dr=new.cv_r2_mean-b.cv_r2_mean; dm=new.cv_mae_mean-b.cv_mae_mean; dg=abs(new.overfit_gap_r2)-abs(b.overfit_gap_r2)
        changes.append(dict(model=new.model,old_cv_r2=b.cv_r2_mean,new_cv_r2=new.cv_r2_mean,delta_cv_r2=dr,old_cv_mae=b.cv_mae_mean,new_cv_mae=new.cv_mae_mean,delta_cv_mae=dm,old_gap=b.overfit_gap_r2,new_gap=new.overfit_gap_r2,delta_abs_gap=dg,all_three_improved=bool(dr>0 and dm<0 and dg<0)))
    if changes: pd.DataFrame(changes).to_csv(out/'before_after.csv',index=False)
    winner=ranked.iloc[0]; print(ranked[['rank','model','variant','cv_r2_mean','cv_mae_mean','overfit_gap_r2']].to_string(index=False))
    print(f"[selected by CV] {winner.model} ({winner.variant})")
    failed=allrows.loc[~allrows.status.eq('ok'),['model','variant','status']].to_dict('records')
    if a.evaluate_holdout:
        if stages[1] is None or failed: raise RuntimeError('Final holdout blocked: improvement stage missing or candidates failed. Review CV results first.')
        # No holdout is scored until CV ranking has been fixed and written.
        path=Path(winner.model_file)
        if not path.is_file(): raise FileNotFoundError(f'Selected model missing: {path}')
        est=joblib.load(path)['model']; pred=est.predict(Xte)
        mse=mean_squared_error(yte,pred)
        pd.DataFrame([dict(model=winner.model,variant=winner.variant,test_r2=r2_score(yte,pred),test_mae=mean_absolute_error(yte,pred),test_mse=mse,test_rmse=np.sqrt(mse))]).to_csv(out/'final_holdout_metrics.csv',index=False)
        pd.DataFrame(dict(repo_id=table.loc[Xte.index,'repo_id'].values,full_name=table.loc[Xte.index,'full_name'].values,actual=yte.values,predicted=pred)).to_csv(out/'final_holdout_predictions.csv',index=False)
    complete(out,{**current,'stage':'comparison','winner':winner.model,'variant':winner.variant,'selection_rule':'thresholds then (1-CV R2)+CV MAE; absolute gap tie-break','evaluated_holdout':a.evaluate_holdout,'provisional':stages[1] is None or bool(failed),'failed':failed,'holdout_previously_seen':True})

if __name__=='__main__': main()
