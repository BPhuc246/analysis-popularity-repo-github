"""Build CV and diagnostic plots without training or selecting on Holdout."""
import argparse
import joblib
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from models.extension_common import ANALYSIS, latest, new_run, complete, load_split


def save(fig,out,name):
    fig.tight_layout(); fig.savefig(out/name,dpi=150,bbox_inches='tight'); plt.close(fig)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--comparison',type=Path); a=p.parse_args()
    source=a.comparison or latest('ket_qua_so_sanh')
    if source is None: raise RuntimeError('Run compare_results first')
    out=new_run('ket_qua_truc_quan'); df=pd.read_csv(source/'ranking_cv.csv'); labels=df.model+' ['+df.variant+']'; x=np.arange(len(df))
    for metric,label,name in [('cv_r2_mean','CV R²','01_cv_r2.png'),('cv_mae_mean','CV MAE','02_cv_mae.png'),('abs_gap','Absolute train–CV R² gap','03_overfit_gap.png')]:
        fig,ax=plt.subplots(figsize=(10,max(4,.42*len(df)))); ax.barh(x,df[metric]); ax.set_yticks(x,labels); ax.invert_yaxis(); ax.set_xlabel(label); ax.axvline(0,color='gray',lw=.7)
        if metric=='cv_r2_mean': ax.axvline(.7,ls='--',color='gray',label='Target 0.7'); ax.legend()
        save(fig,out,name)
    fig,ax=plt.subplots(figsize=(10,max(4,.45*len(df)))); ax.barh(x-.17,df.train_r2_mean,height=.32,label='Train R²'); ax.barh(x+.17,df.cv_r2_mean,height=.32,label='Validation R²'); ax.set_yticks(x,labels); ax.invert_yaxis(); ax.legend(); save(fig,out,'04_train_validation.png')
    slide_rows=df[df.variant.eq('slide67')]
    slide=Path(slide_rows.iloc[0].source_dir) if len(slide_rows) else None
    if slide:
        simple_path=slide/'models'/'Simple_Linear.joblib'
        if simple_path.exists():
            spec,table,Xtr,Xte,ytr,yte=load_split()
            est=joblib.load(simple_path)['model']
            col=spec.numeric_cols()[int(est.named_steps['select'].get_support(indices=True)[0])]
            mask=Xtr[col].notna(); xx=Xtr.loc[mask,col].to_numpy(); yy=ytr.loc[mask].to_numpy(); pp=est.predict(Xtr.loc[mask]); order=np.argsort(xx)
            fig,ax=plt.subplots(); ax.scatter(xx,yy,s=6,alpha=.22,label='Train actual'); ax.plot(xx[order],pp[order],color='black',label='Fitted line'); ax.set(xlabel=col,ylabel='Popularity'); ax.legend(); save(fig,out,'00_simple_regression.png')
        for model,param,file in [('Polynomial_Linear','param_pre__poly__poly__degree','05_polynomial_degree.png'),('Ridge_Curve','param_model__alpha','06_ridge_alpha.png')]:
            path=slide/f'{model}_cv_detail.csv'
            if not path.exists(): continue
            d=pd.read_csv(path).sort_values(param); fig,ax=plt.subplots(); ax.plot(d[param],d.mean_train_r2,'o-',label='Train'); ax.plot(d[param],d.mean_test_r2,'o-',label='CV'); ax.set_xlabel(param); ax.set_ylabel('R²'); ax.legend()
            if model=='Ridge_Curve': ax.set_xscale('log')
            save(fig,out,file)
        path=slide/'Polynomial_Ridge_cv_detail.csv'
        if path.exists():
            d=pd.read_csv(path); fig,ax=plt.subplots();
            for degree,g in d.groupby('param_pre__poly__poly__degree'):
                g=g.sort_values('param_model__alpha'); ax.plot(g.param_model__alpha,g.mean_test_r2,'o-',label=f'degree {degree}')
            ax.set_xscale('log'); ax.set_xlabel('alpha'); ax.set_ylabel('CV R²'); ax.legend(); save(fig,out,'07_polynomial_ridge.png')
    before=source/'before_after.csv'
    if before.exists():
        d=pd.read_csv(before); x=np.arange(len(d)); fig,axes=plt.subplots(1,3,figsize=(14,4))
        for ax,m in zip(axes,['cv_r2','cv_mae','gap']):
            ax.bar(x-.18,d['old_'+m],.35,label='Original'); ax.bar(x+.18,d['new_'+m],.35,label='Improved'); ax.set_xticks(x,d.model,rotation=25); ax.set_title(m); ax.legend()
        save(fig,out,'08_before_after.png')
    prep=latest('ket_qua_tien_xu_ly')
    if prep:
        d=pd.read_csv(prep/'experiments_E0_E5.csv').dropna(subset=['cv_r2_mean']); fig,ax=plt.subplots(figsize=(10,5)); ax.barh(d.experiment,d.cv_r2_mean); ax.set_xlabel('Ridge CV R²'); save(fig,out,'09_preprocessing.png')
    pred=source/'final_holdout_predictions.csv'
    if pred.exists():
        d=pd.read_csv(pred); actual=d.actual; predicted=d.predicted; lo=min(actual.min(),predicted.min()); hi=max(actual.max(),predicted.max())
        fig,ax=plt.subplots(); ax.scatter(actual,predicted,s=8,alpha=.35); ax.plot([lo,hi],[lo,hi],'--'); ax.set(xlabel='Actual',ylabel='Predicted'); save(fig,out,'10_actual_predicted.png')
        fig,ax=plt.subplots(); ax.scatter(predicted,actual-predicted,s=8,alpha=.35); ax.axhline(0,ls='--'); ax.set(xlabel='Predicted',ylabel='Residual (actual - predicted)'); save(fig,out,'11_residual.png')
        fig,ax=plt.subplots(); bins=np.linspace(lo,hi,31); ax.hist(actual,bins=bins,density=True,alpha=.5,label='Actual'); ax.hist(predicted,bins=bins,density=True,alpha=.5,label='Predicted'); ax.legend(); save(fig,out,'12_distribution.png')
    complete(out,{'stage':'visualization','comparison':str(source),'plots':sorted(p.name for p in out.glob('*.png'))})

if __name__=='__main__': main()
