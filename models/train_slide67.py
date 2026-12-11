"""Supplement Bài 06–07. CV on Train only; no original outputs overwritten."""
import argparse
import numpy as np
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from scipy.sparse import csr_matrix
from models.candidates import Candidate, get_candidates
from models.extension_common import OPTIONS, load_split, fingerprint, cv_for, new_run, run_candidates, complete
from preprocessing.notebooks.chuan_hoa.transformers import build_preprocessor


def build_candidates(spec, X, y, quick=False, ridge_curve=False):
    # Feature selection inside each CV fold. f_regression ranks absolute Pearson correlation
    # after median imputation. This is deliberately stricter than selecting once on all Train.
    num=ColumnTransformer([('numeric',SimpleImputer(strategy='median'),spec.numeric_cols())],sparse_threshold=0)
    simple=Pipeline([('num',num),('select',SelectKBest(f_regression,k=1)),('scale',StandardScaler()),('model',LinearRegression())])
    poly=Pipeline([('pre',build_preprocessor(spec,mode='poly',scaler='standard')),('model',LinearRegression())])
    orig={c.name:c for c in get_candidates(spec,X,y,quick=quick,**OPTIONS)}
    # Retain all original features and OLS, but use the sparse LSQR solver.
    # Dense least squares can amplify nearly dependent encoded columns.
    multiple=orig['Multiple Linear']
    multiple.estimator.steps.insert(-1, ('to_sparse', FunctionTransformer(csr_matrix, accept_sparse=True)))
    pr=orig['Polynomial Ridge']
    if quick:
        pr.param_grid={'pre__poly__poly__degree':[1,2], 'model__alpha':[.1,10.]}
    result=[Candidate('Simple Linear',simple,group='slide6'),multiple,
            Candidate('Polynomial Linear',poly,{'pre__poly__poly__degree':[2,3]},group='slide6'),pr]
    if ridge_curve:
        ridge=orig['Ridge']; ridge.name='Ridge Curve'; ridge.group='diagnostic'
        if quick: ridge.param_grid={'model__alpha':[.01,1.,100.]}
        result.append(ridge)
    return result


def main():
    p=argparse.ArgumentParser(); p.add_argument('--jobs',type=int,default=2); p.add_argument('--quick',action='store_true'); p.add_argument('--ridge-curve',action='store_true'); a=p.parse_args()
    spec,table,Xtr,Xte,ytr,yte=load_split()
    out=new_run('ket_qua_slide67',a.quick)
    results=run_candidates(build_candidates(spec,Xtr,ytr,a.quick,a.ridge_curve),Xtr,ytr,cv_for(a.quick),out,a.jobs,a.quick)
    complete(out,{**fingerprint(table,Xtr,Xte),'stage':'slide67','multiple_linear_solver':'sparse_lsqr','failed':results.loc[results.status.ne('ok'),'model'].tolist()},a.quick)
    print(results[['model','status','cv_r2_mean','cv_mae_mean','overfit_gap_r2']].to_string(index=False))

if __name__=='__main__': main()
