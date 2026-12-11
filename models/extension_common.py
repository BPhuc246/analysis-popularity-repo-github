"""Shared utilities for IE313 extensions. Original project files are not modified."""
import hashlib
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split, GridSearchCV, RandomizedSearchCV, cross_validate
from sklearn.base import clone
from sklearn.metrics import mean_squared_error
from preprocessing.notebooks.chuan_hoa.config import (
    ROOT, FEATURES_PATH, MANIFEST_PATH, TEST_SIZE, RANDOM_STATE, CV_FOLDS, N_ITER,
    R2_THRESHOLD, MAE_THRESHOLD, TARGET_VERSION,
)
from models.train_select import load_features

OPTIONS = dict(scaler="standard", language="multihot", use_description=False)
SCORING = dict(r2="r2", mae="neg_mean_absolute_error", mse="neg_mean_squared_error", rmse="neg_root_mean_squared_error")
ANALYSIS = ROOT / "analysis"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_split():
    spec, table = load_features(FEATURES_PATH, MANIFEST_PATH)
    X = table[spec.all_columns()]
    y = table["popularity"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    print(f"[split] train={len(Xtr)} holdout={len(Xte)} features={X.shape[1]}", flush=True)
    return spec, table, Xtr, Xte, ytr, yte


def fingerprint(table, Xtr, Xte):
    return dict(features_sha256=sha(FEATURES_PATH), manifest_sha256=sha(MANIFEST_PATH),
                train_ids_sha256=hashlib.sha256(table.loc[Xtr.index, 'repo_id'].astype(str).str.cat(sep='\n').encode()).hexdigest(),
                holdout_ids_sha256=hashlib.sha256(table.loc[Xte.index, 'repo_id'].astype(str).str.cat(sep='\n').encode()).hexdigest(),
                n_train=len(Xtr), n_holdout=len(Xte), random_state=RANDOM_STATE, target=TARGET_VERSION, options=OPTIONS)


def cv_for(quick=False):
    return KFold(n_splits=3 if quick else CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def new_run(stage, quick=False):
    p = ANALYSIS / stage / (('quick_' if quick else 'run_') + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    p.mkdir(parents=True, exist_ok=False)
    (p/'models').mkdir()
    print(f"[output] {p}", flush=True)
    return p


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding='utf-8')


def complete(path, meta, quick=False):
    write_json(path/'run_summary.json', {**meta, 'quick': quick, 'cv_folds': 3 if quick else CV_FOLDS, 'complete': True})
    print(f"[done] {path}", flush=True)


def latest(stage):
    folder = ANALYSIS/stage
    paths = sorted(folder.glob('run_*'), reverse=True) if folder.exists() else []
    for p in paths:
        if (p/'run_summary.json').exists():
            meta = json.loads((p/'run_summary.json').read_text(encoding='utf-8'))
            if meta.get('complete') and not meta.get('quick'):
                return p
    return None


def safe_name(name):
    return name.replace(' ', '_')


def balanced_refit(r):
    """Within 0.005 R2 and 0.002 MAE of near-best, prefer smallest absolute gap."""
    v = np.asarray(r['mean_test_r2']); mae = -np.asarray(r['mean_test_mae'])
    gap = np.abs(np.asarray(r['mean_train_r2']) - v)
    valid = np.isfinite(v) & np.isfinite(mae) & np.isfinite(gap)
    if not valid.any():
        raise ValueError('No valid CV candidate')
    near = np.flatnonzero(valid & (v >= np.max(v[valid]) - .005))
    near = near[mae[near] <= np.min(mae[near]) + .002]
    return int(min(near, key=lambda i: (gap[i], -v[i], mae[i])))


def evaluate(cand, X, y, cv, jobs=2, quick=False, balanced=False, random_search=False, n_iter=None):
    from time import perf_counter
    t0 = perf_counter()
    grid = cand.param_grid
    if grid is None:
        r = cross_validate(cand.estimator, X, y, cv=cv, scoring=SCORING, return_train_score=True, n_jobs=jobs, error_score='raise')
        est = clone(cand.estimator).fit(X,y)
        m = dict(cv_r2_mean=r['test_r2'].mean(), cv_r2_std=r['test_r2'].std(), cv_mae_mean=-r['test_mae'].mean(),
                 cv_mse_mean=-r['test_mse'].mean(), cv_rmse_mean=-r['test_rmse'].mean(), train_r2_mean=r['train_r2'].mean(), best_params='{}', search='none')
        detail = pd.DataFrame({'fold':np.arange(1,len(r['test_r2'])+1),'train_r2':r['train_r2'], 'validation_r2':r['test_r2'], 'validation_mae':-r['test_mae'], 'validation_mse':-r['test_mse']})
    else:
        common = dict(cv=cv, scoring=SCORING, refit=balanced_refit if balanced else 'r2', return_train_score=True, n_jobs=jobs, error_score='raise')
        combos = int(np.prod([len(v) for v in grid.values()]))
        if random_search or combos>60:
            search = RandomizedSearchCV(cand.estimator,grid,n_iter=min(combos, n_iter or (3 if quick else N_ITER)),random_state=RANDOM_STATE,**common)
            kind='random'
        else:
            search = GridSearchCV(cand.estimator,grid,**common); kind='grid'
        search.fit(X,y)
        i=search.best_index_; r=search.cv_results_; est=search.best_estimator_
        m=dict(cv_r2_mean=r['mean_test_r2'][i],cv_r2_std=r['std_test_r2'][i],cv_mae_mean=-r['mean_test_mae'][i],
               cv_mse_mean=-r['mean_test_mse'][i],cv_rmse_mean=-r['mean_test_rmse'][i],train_r2_mean=r['mean_train_r2'][i],best_params=str(search.best_params_),search=kind)
        detail=pd.DataFrame(r)
        detail['overfit_gap_r2']=detail['mean_train_r2']-detail['mean_test_r2']
        detail['selected']=np.arange(len(detail))==i
    m['overfit_gap_r2']=m['train_r2_mean']-m['cv_r2_mean']
    m['runtime_seconds']=round(perf_counter()-t0,1)
    m['meets_target']=bool(m['cv_r2_mean']>R2_THRESHOLD and m['cv_mae_mean']<MAE_THRESHOLD)
    return est,m,detail


def run_candidates(cands, X, y, cv, out, jobs=2, quick=False, balanced=False, random_search=False):
    rows=[]
    for cand in cands:
        print(f'[train] {cand.name}',flush=True)
        try:
            est,m,detail=evaluate(cand,X,y,cv,jobs,quick,balanced,random_search)
            stem=safe_name(cand.name)
            detail.to_csv(out/f'{stem}_cv_detail.csv',index=False)
            model_path=out/'models'/f'{stem}.joblib'
            joblib.dump({'model':est,'model_name':cand.name,'cv_metrics':m,'preprocess_options':OPTIONS},model_path,compress=3)
            rows.append(dict(model=cand.name,group=cand.group,status='ok',model_file=f'models/{stem}.joblib',**m))
            print(f"[cv] R2={m['cv_r2_mean']:.6f} MAE={m['cv_mae_mean']:.6f} gap={m['overfit_gap_r2']:.6f}",flush=True)
        except Exception as e:
            rows.append(dict(model=cand.name,group=cand.group,status=f'failed: {type(e).__name__}: {e}'))
            print(f'[failed] {cand.name}: {e}',flush=True)
        pd.DataFrame(rows).to_csv(out/'cv_results.csv',index=False)
    if not rows or not any(r['status']=='ok' for r in rows):
        raise RuntimeError('No successful candidates; see cv_results.csv')
    return pd.DataFrame(rows)
