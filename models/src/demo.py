from pathlib import Path
from datetime import datetime, timedelta, timezone
from urllib.parse import urlsplit, parse_qs
import hashlib
import importlib.metadata as metadata
import json
import os
import re
import time

import joblib
import numpy as np
import pandas as pd
import requests

import sys
import subprocess
from pathlib import Path
from streamlit.runtime.scriptrunner import get_script_run_ctx

if __name__ == "__main__":
    if get_script_run_ctx(suppress_warning=True) is None:
        subprocess.run([
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(Path(__file__).resolve())
        ])
        sys.exit(0)

DEMO_VERSION = "IE313 Demo Final 1.1"
APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent if APP_DIR.name == "src" else APP_DIR
COUNT = ['size_kb','open_issues_count','subscribers_count','closed_issues_count','total_issues_count','open_pull_requests_count','closed_pull_requests_count','merged_pull_requests_count','commits_last_30_days','commits_last_90_days','total_commits_count','total_releases_count','description_length','num_languages','num_topics']
NUM = ['repo_age_days','days_since_last_push','commit_rate_90d','issue_close_ratio','pr_merge_ratio']
BOOL = ['readme_present','has_issues','has_wiki']
CAT = ['primary_language','license_key']
TEXT = ['topics_text','languages_text','description_text']
FEATURES = COUNT + NUM + BOOL + CAT + TEXT
FORBIDDEN = {'popularity','repo_id','full_name','star_count','stargazers_count','forks_count','stars','forks','owner','repo_name','created_at','updated_at','pushed_at'}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def parse_repo(value):
    value = value.strip()
    if value.startswith('github.com/'):
        value = 'https://' + value
    if '://' in value:
        u = urlsplit(value)
        if u.scheme not in ('http','https') or u.netloc.lower() not in ('github.com','www.github.com') or u.query or u.fragment:
            raise ValueError('Chỉ nhập URL GitHub repository, không kèm query hoặc fragment.')
        value = u.path.strip('/')
    value = value.rstrip('/')
    if value.endswith('.git'): value = value[:-4]
    if not re.fullmatch(r'[A-Za-z0-9-]+/[A-Za-z0-9_.-]+', value) or value.split('/')[1] in ('.','..'):
        raise ValueError('Nhập owner/repository hoặc https://github.com/owner/repository.')
    return value


class APIError(RuntimeError):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


class GitHubAPI:
    def __init__(self, token=''):
        self.session = requests.Session()
        self.session.headers.update({'Accept':'application/vnd.github+json','X-GitHub-Api-Version':'2022-11-28','User-Agent':'IE313-Popularity-Demo'})
        if token: self.session.headers['Authorization'] = 'Bearer ' + token.strip()

    def get(self, path, params=None):
        try:
            response = self.session.get('https://api.github.com'+path, params=params, timeout=(5,20))
        except requests.RequestException as exc:
            raise APIError('Không kết nối được GitHub API (mạng hoặc timeout).') from exc
        code = response.status_code
        if code in (403,429):
            raise APIError('GitHub từ chối hoặc giới hạn API; thử token hợp lệ hoặc chế độ snapshot.', code)
        if code == 401: raise APIError('GitHub token không hợp lệ.', code)
        if code == 404: raise APIError('Không tìm thấy hoặc không có quyền truy cập.', code)
        if code >= 400: raise APIError(f'GitHub API trả HTTP {code}.', code)
        try: data = response.json()
        except ValueError as exc: raise APIError('GitHub API không trả JSON hợp lệ.') from exc
        return data, response.links

    def search_count(self, repo, filters):
        data, _ = self.get('/search/issues', {'q':f'repo:{repo} {filters}','per_page':1})
        if data.get('incomplete_results') or 'total_count' not in data:
            raise APIError('GitHub Search trả dữ liệu chưa đầy đủ.')
        return int(data['total_count'])

    def list_count(self, path, params=None, empty_409=False):
        params = dict(params or {}, per_page=1)
        try: data, links = self.get(path, params)
        except APIError as exc:
            if empty_409 and exc.status == 409: return 0
            raise
        if not isinstance(data,list): raise APIError('API danh sách trả sai định dạng.')
        if not data: return 0
        # With one result per page, last page = total item count.
        if 'last' in links:
            n = parse_qs(urlsplit(links['last']['url']).query).get('page')
            if n and int(n[0]) >= 1: return int(n[0])
        if 'next' not in links: return len(data)
        # Some endpoints omit last. Never guess/truncate a count.
        raise APIError('API không cung cấp trang cuối; không xác định được tổng số.')


def ratio(a,b):
    return a/b if pd.notna(a) and pd.notna(b) and b > 0 else np.nan


def collect(repo, token='', progress=lambda _:None, api=None, now=None):
    api = api or GitHubAPI(token)
    now = now or datetime.now(timezone.utc)
    progress('Kiểm tra repository')
    info,_ = api.get('/repos/'+repo)
    repo = parse_repo(info['full_name'])
    base = '/repos/'+repo
    warnings = []
    def optional(label, fn, default=np.nan):
        try: return fn()
        except (APIError, ValueError, KeyError, TypeError) as e:
            warnings.append(f'{label}: {e}'); return default
    def age(key):
        val=info.get(key)
        return max(0,(now-datetime.fromisoformat(val.replace('Z','+00:00'))).total_seconds()/86400) if val else np.nan
    def boolean(key):
        return int(info[key]) if isinstance(info.get(key), bool) else np.nan
    progress('Thu thập issues và pull requests')
    # GitHub repository open_issues_count includes PRs; keep raw field separately.
    closed = optional('closed_issues_count',lambda:api.search_count(repo,'is:issue is:closed'))
    total = optional('total_issues_count',lambda:api.search_count(repo,'is:issue'))
    op = optional('open_pull_requests_count',lambda:api.search_count(repo,'is:pr is:open'))
    cp = optional('closed_pull_requests_count',lambda:api.search_count(repo,'is:pr is:closed'))
    mp = optional('merged_pull_requests_count',lambda:api.search_count(repo,'is:pr is:merged'))
    progress('Thu thập commits và releases')
    def commits(days=None):
        params={'sha':info['default_branch']} if info.get('default_branch') else {}
        params['until']=now.isoformat().replace('+00:00','Z')
        if days is not None: params['since']=(now-timedelta(days=days)).isoformat().replace('+00:00','Z')
        return api.list_count(base+'/commits',params,empty_409=True)
    c30=optional('commits_last_30_days',lambda:commits(30))
    c90=optional('commits_last_90_days',lambda:commits(90))
    ct=optional('total_commits_count',lambda:commits())
    releases=optional('total_releases_count',lambda:api.list_count(base+'/releases'))
    progress('Thu thập ngôn ngữ, topics và README')
    languages=optional('languages',lambda:list(api.get(base+'/languages')[0].keys()),None)
    topics=info.get('topics')
    if topics is None: topics=optional('topics',lambda:api.get(base+'/topics')[0]['names'],None)
    def readme():
        try: api.get(base+'/readme'); return 1
        except APIError as e:
            if e.status == 404 and not info.get('private'): return 0
            raise
    rm=optional('readme_present',readme)
    desc=info.get('description') or ''
    lic=info.get('license')
    row=dict(size_kb=info.get('size',np.nan),open_issues_count=info.get('open_issues_count',np.nan),subscribers_count=info.get('subscribers_count',np.nan),closed_issues_count=closed,total_issues_count=total,open_pull_requests_count=op,closed_pull_requests_count=cp,merged_pull_requests_count=mp,commits_last_30_days=c30,commits_last_90_days=c90,total_commits_count=ct,total_releases_count=releases,description_length=len(desc),num_languages=len(languages) if languages is not None else np.nan,num_topics=len(topics) if topics is not None else np.nan,repo_age_days=age('created_at'),days_since_last_push=age('pushed_at'),commit_rate_90d=ratio(c90,90),issue_close_ratio=ratio(closed,total),pr_merge_ratio=ratio(mp,cp),readme_present=rm,has_issues=boolean('has_issues'),has_wiki=boolean('has_wiki'),primary_language=(info.get('language') or 'Unknown') if 'language' in info else np.nan,license_key=(lic.get('key') or 'other') if isinstance(lic,dict) else ('none' if 'license' in info else np.nan),topics_text=' '.join(topics) if topics is not None else '',languages_text=' '.join(x.replace(' ','-') for x in languages) if languages is not None else '',description_text=desc)
    if info.get('archived'): warnings.append('Repository archived: phân phối hoạt động có thể khác tập huấn luyện.')
    if info.get('private'): warnings.append('Repository private: API có thể thiếu trường do quyền truy cập.')
    if pd.notna(closed) and pd.notna(total) and closed>total: warnings.append('Số liệu issues không nhất quán tại thời điểm gọi API.'); row['issue_close_ratio']=np.nan
    if pd.notna(mp) and pd.notna(cp) and mp>cp: warnings.append('Số liệu PR không nhất quán tại thời điểm gọi API.'); row['pr_merge_ratio']=np.nan
    display={k:info.get(k) for k in ['full_name','html_url','description','created_at','pushed_at','stargazers_count','forks_count','subscribers_count','archived','private']}
    return {'row':row,'info':display,'warnings':warnings,'collected_at':now.isoformat(),'source':'GitHub API trực tiếp','languages':languages,'topics':topics}


def frame_for_model(data, features=FEATURES):
    if list(features)!=FEATURES or set(features)&FORBIDDEN: raise ValueError('Schema registry khác schema 28 feature của notebook. Không dự đoán.')
    missing=set(features)-set(data)
    if missing: raise ValueError(f'Thiếu cột: {sorted(missing)}')
    x=pd.DataFrame([data])[features].copy()
    for c in COUNT+NUM+BOOL:
        x[c]=pd.to_numeric(x[c],errors='raise').astype(float)
        if np.isinf(x[c]).any() or (x[c].dropna()<0).any(): raise ValueError(f'Giá trị không hợp lệ: {c}')
    for c in BOOL:
        if not x[c].dropna().isin([0,1]).all(): raise ValueError(f'{c} phải là 0/1')
    for c in TEXT: x[c]=x[c].fillna('').astype(str)
    for c in CAT: x[c]=x[c].astype(object).where(x[c].notna(),np.nan)
    return x


def discover_runs(root=ROOT):
    result={}
    for p in sorted((root/'saved_models').glob('*/registry.json'),key=lambda p:p.stat().st_mtime,reverse=True):
        try:
            reg=read_json(p); names=reg['top5']; run=reg['run_id']
            if run!=p.parent.name or not 1<=len(names)<=5 or len(set(names))!=len(names) or reg['best_model'] not in names or reg['features']!=FEATURES: continue
            if not all(re.fullmatch(r'[A-Za-z0-9_]+',n) and (p.parent/f'{n}.joblib').is_file() for n in names): continue
            result[run]=reg
        except (OSError,ValueError,KeyError,TypeError): continue
    return result


def predict(model,x):
    p=np.asarray(model.predict(x),dtype=float).ravel()
    if len(p)!=len(x) or not np.isfinite(p).all(): raise ValueError('Mô hình trả kết quả không hợp lệ.')
    return np.clip(p,0,1)


def local_explanation(model,x,train):
    """One-feature reference substitution, not SHAP and not additive."""
    rows=[]; names=[]; ref=[]
    for c in COUNT+NUM+BOOL+CAT:
        vals=train[c].dropna()
        if vals.empty or pd.isna(x.iloc[0][c]): continue
        v=vals.median() if c in COUNT+NUM else vals.mode().iloc[0]
        alt=x.copy(); alt.loc[alt.index[0],c]=v
        rows.append(alt); names.append(c); ref.append(v)
    if not rows: return pd.DataFrame(columns=['feature','delta','reference','actual'])
    score=predict(model,x)[0]; p=predict(model,pd.concat(rows,ignore_index=True))
    out=pd.DataFrame({'feature':names,'delta':score-p,'reference':ref,'actual':[x.iloc[0][c] for c in names]})
    return out.loc[out.delta.abs().sort_values(ascending=False).index].reset_index(drop=True)


def performance_figure(table, keys, ylabel, colors, target=None, title=None):
    """Grouped bars for independent metrics; never sum CV and Test R²."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    data = table[keys].apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan).dropna(how='all')
    if data.empty:
        return None
    fig, ax = plt.subplots(figsize=(10.5, 4.1), dpi=135)
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    x = np.arange(len(data)); width = min(.58, .72 / len(keys))
    values = data.to_numpy(dtype=float)
    finite = values[np.isfinite(values)]
    bottom = min(0., float(finite.min()))
    top = max(0., float(finite.max()), target[0] if target else 0.)
    if ylabel == 'R²': top = max(1., top)
    span = max(top-bottom, .01)
    for i, key in enumerate(keys):
        y = data[key].to_numpy(dtype=float)
        pos = x + (i-(len(keys)-1)/2)*width
        ok = np.isfinite(y)
        bars = ax.bar(pos[ok], y[ok], width*.92, color=colors[i], label=key, zorder=3)
        for b, v in zip(bars, y[ok]):
            ax.annotate(f'{v:.4f}', (b.get_x()+b.get_width()/2, v),
                        xytext=(0, 5 if v >= 0 else -5), textcoords='offset points',
                        ha='center', va='bottom' if v >= 0 else 'top', fontsize=9, color='#24354B', zorder=5,
                        bbox=dict(facecolor='white', edgecolor='none', pad=.6, alpha=.95))
    if target:
        ax.axhline(target[0], color='#64748B', linestyle='--', linewidth=1.3, label=target[1], zorder=2)
    ax.axhline(0, color='#64748B', linewidth=.8)
    upper = 1.0 if ylabel == 'R²' and finite.max() <= .9 else top + .19*span
    ax.set_ylim(bottom - (.13*span if bottom < 0 else 0), upper)
    ax.set_xticks(x, [str(n).replace('Stacking_Ensemble','Stacking\nEnsemble').replace('_',' ') for n in data.index])
    ax.set_ylabel(ylabel, color='#24354B', fontsize=11)
    ax.set_xlabel('Mô hình', color='#24354B', labelpad=10)
    if title: ax.set_title(title, loc='left', fontsize=13, fontweight='bold', color='#24354B', pad=35)
    ax.tick_params(axis='both', labelsize=10, colors='#24354B', length=0)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.grid(axis='y', color='#E2E8F0', linewidth=.8, zorder=0)
    for spine in ('top','right','left'): ax.spines[spine].set_visible(False)
    ax.spines['bottom'].set_color('#CBD5E1')
    if len(keys)>1 or target:
        ax.legend(loc='upper center', bbox_to_anchor=(.5,1.04), ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(pad=1.4)
    return fig



def explanation_figure(explanation):
    """Signed one-feature sensitivity, plotted in descending absolute order."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, max(3, .42*len(explanation)+1.3)), dpi=135)
    data = explanation.iloc[::-1]
    v = data['delta'].to_numpy(dtype=float)
    bars = ax.barh(data['feature'], v, color=np.where(v >= 0, '#0F766E', '#C2410C'))
    span = max(float(np.max(np.abs(v))), .001)
    ax.set_xlim(min(0.,float(v.min()))-.25*span, max(0.,float(v.max()))+.25*span)
    for bar, value in zip(bars, v):
        ax.annotate(f'{value:+.4f}', (value, bar.get_y()+bar.get_height()/2),
                    xytext=(5 if value >= 0 else -5, 0), textcoords='offset points',
                    ha='left' if value >= 0 else 'right', va='center', fontsize=9)
    ax.axvline(0, color='#64748B', linewidth=.9)
    ax.set_xlabel('Delta Popularity: điểm gốc − điểm khi thay feature')
    ax.set_title('Độ nhạy dự đoán theo từng đặc trưng', loc='left', fontweight='bold')
    ax.grid(axis='x', alpha=.2); ax.set_axisbelow(True)
    for side in ('top','right'): ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig

def main():
    import streamlit as st
    from sklearn.model_selection import train_test_split
    st.set_page_config(page_title='IE313 | GitHub Popularity',page_icon='📊',layout='wide')
    st.title('GitHub Repository Popularity')
    st.caption('IE313 · Repository Analyzer / Machine Learning Inference · '+DEMO_VERSION)
    st.info('Popularity = (RankPct(Stars) + RankPct(Forks)) / 2. Đây là chỉ số phổ biến tương đối theo snapshot huấn luyện, không phải xác suất thành công hay dự báo tương lai.')
    runs=discover_runs()
    if not runs:
        st.error(f'Không tìm thấy registry.json và đủ model .joblib tại {ROOT / "saved_models"}. Đặt demo.py trong models/src/ hoặc models/ và giữ kết quả Notebook 05.'); st.stop()
    with st.sidebar:
        st.header('Cấu hình demo')
        run=st.selectbox('Lần thực nghiệm',list(runs))
        reg=runs[run]; names=reg['top5']; best=reg['best_model']
        default=best
        chosen=st.multiselect('Chọn 1–5 mô hình',names,default=[default],key='models_'+run)
        token=st.text_input('GitHub token (tùy chọn)',type='password',help='Chỉ dùng để gọi GitHub API; không ghi ra file.') or os.getenv('GITHUB_TOKEN','')
        st.caption(f'Mô hình được chọn theo CV: {best}')
        st.caption(DEMO_VERSION)
    md=ROOT/'saved_models'/run; od=ROOT/'output'/run
    manifest=read_json(od/'run_manifest.json') if (od/'run_manifest.json').exists() else {}
    if manifest and manifest.get('run_id') != run:
        st.warning('Run manifest không khớp registry. Không dùng manifest để phân nhóm hoặc giải thích.')
        manifest = {}
    @st.cache_data(show_spinner=False)
    def dataset(path,stamp): return pd.read_csv(path)
    @st.cache_resource(show_spinner=False)
    def load_model(path,stamp): return joblib.load(path)
    def get_model(name):
        p=md/f'{name}.joblib'; return load_model(str(p),p.stat().st_mtime_ns)
    bad=[]
    for pkg, expected in reg.get('versions',{}).items():
        try: actual=metadata.version(pkg)
        except metadata.PackageNotFoundError: actual='chưa cài'
        if actual!=expected: bad.append(f'{pkg}: {actual} (train: {expected})')
    if bad: st.warning('Môi trường khác lúc train. Nên dùng đúng phiên bản trước khi suy luận: '+ '; '.join(bad))
    dpath=ROOT/'data'/'github_features.csv'; df=None; train=None; match=False
    if dpath.exists():
        df=dataset(str(dpath),dpath.stat().st_mtime_ns)
        match=bool(manifest.get('data_sha256')) and hashlib.sha256(dpath.read_bytes()).hexdigest()==manifest['data_sha256']
        if match and 'popularity' in df and {'seed','test_size'}<=set(manifest):
            train,_=train_test_split(df,test_size=manifest['test_size'],random_state=manifest['seed'])
        elif not match: st.warning('Không xác minh được hash dataset với run manifest; tắt phân nhóm và giải thích theo tập Train.')
    tabs=st.tabs(['01 · Analyzer','02 · Repository Overview','03 · Prediction Result','04 · Model Performance'])
    with tabs[0]:
        st.subheader('Phân tích repository')
        mode=st.radio('Nguồn dữ liệu',['GitHub API trực tiếp','Snapshot từ dataset (dự phòng)'],horizontal=True)
        if mode.startswith('GitHub'):
            val=st.text_input('URL hoặc owner/repository','https://github.com/facebook/react')
            if st.button('Analyze Repository',type='primary'):
                st.session_state.pop('analysis',None)
                st.session_state.pop('predictions',None)
                try:
                    repo=parse_repo(val)
                    with st.status('Đang thu thập dữ liệu...',expanded=True) as status:
                        record=collect(repo,token,progress=lambda text:status.update(label=text))
                        status.update(label='Đã thu thập dữ liệu',state='complete')
                    st.session_state.analysis=record
                    st.success('Mở tab Repository Overview và Prediction Result để xem kết quả.')
                except (APIError,ValueError,KeyError,TypeError) as e: st.error(str(e)); st.info('Có thể chuyển sang chế độ snapshot nếu API không khả dụng.')
        else:
            if df is None or 'full_name' not in df: st.error('Thiếu github_features.csv.')
            else:
                examples=df.full_name.astype(str).tolist()
                sample=st.selectbox('Repository có trong snapshot',examples)
                if st.button('Analyze snapshot',type='primary'):
                    st.session_state.pop('predictions',None)
                    r=df.loc[df.full_name==sample].iloc[0]
                    st.session_state.analysis={'row':r[FEATURES].to_dict(),'info':{'full_name':sample,'html_url':'https://github.com/'+sample,'description':r['description_text'],'subscribers_count':r['subscribers_count']},'warnings':['Dữ liệu lưu tại snapshot, không phải số liệu API hiện tại. Repository có thể đã xuất hiện trong dữ liệu refit.'],'collected_at':'Snapshot dataset; xem manifest nếu có ngày','source':'Snapshot dự phòng'}
        st.caption('Gợi ý thử facebook/react, microsoft/vscode hoặc một repository nhỏ. Dùng token nếu API giới hạn.')
    record=st.session_state.get('analysis')
    with tabs[1]:
        st.subheader('Repository Overview')
        if not record: st.info('Hãy phân tích một repository ở tab Analyzer.')
        else:
            info=record['info']; st.markdown(f"**{info.get('full_name','')}**"); st.caption(f"Nguồn: {record['source']} · Thời điểm: {record['collected_at']}")
            st.write(info.get('description') or 'Không có mô tả')
            a,b,c=st.columns(3)
            for col,label,key in [(a,'Stars (chỉ hiển thị)','stargazers_count'),(b,'Forks (chỉ hiển thị)','forks_count'),(c,'Subscribers','subscribers_count')]: col.metric(label,info.get(key) if info.get(key) is not None else 'N/A')
            st.json({k:info[k] for k in ('created_at','pushed_at','archived','private','html_url') if k in info},expanded=False)
            for w in record['warnings']: st.warning(w)
            st.dataframe(pd.DataFrame({'Model input':FEATURES,'Giá trị':[str(record['row'].get(c)) if pd.notna(record['row'].get(c)) else 'Thiếu / N/A' for c in FEATURES]}),hide_index=True,use_container_width=True)
            st.caption('Stars và Forks không đi vào model. NaN biến số được xử lý bằng imputer đã fit; text thiếu dùng chuỗi rỗng như notebook.')
            if train is not None:
                with st.expander('So sánh với trung vị tập Train'):
                    numeric = ['subscribers_count','commits_last_90_days','total_commits_count','total_issues_count','total_releases_count','repo_age_days','num_languages','num_topics']
                    comparison = pd.DataFrame({'Đặc trưng':numeric,'Repository':[record['row'].get(c) for c in numeric],'Trung vị Train':[train[c].median() for c in numeric]})
                    st.dataframe(comparison,hide_index=True,use_container_width=True)
                    st.caption('So sánh mô tả dữ liệu, không phải bằng chứng về nguyên nhân gây phổ biến.')
    with tabs[2]:
        st.subheader('Popularity Prediction')
        if not record: st.info('Hãy phân tích một repository trước.')
        elif not chosen: st.warning('Chọn ít nhất một mô hình ở sidebar.')
        else:
            try: x=frame_for_model(record['row'],reg['features'])
            except (ValueError,TypeError) as exc: st.error(str(exc)); x=None
            if x is not None:
                critical=['closed_issues_count','total_issues_count','open_pull_requests_count','closed_pull_requests_count','merged_pull_requests_count','commits_last_30_days','commits_last_90_days','total_commits_count','total_releases_count','num_languages','num_topics','readme_present','subscribers_count']
                missing=[c for c in critical if pd.isna(x.iloc[0][c])]
                allow=True
                if missing:
                    st.warning('Thiếu dữ liệu API: '+', '.join(missing)+'. Kết quả nếu tiếp tục chỉ mang tính minh họa, có thể kém tin cậy.')
                    allow=st.checkbox('Chấp nhận dự đoán với dữ liệu thiếu (pipeline imputation)',key='allow_missing')
                if allow:
                    if st.button('Predict Popularity',type='primary'):
                        st.session_state.pop('predictions',None)
                        results={}; errs=[]
                        with st.spinner('Đang nạp pipeline và suy luận...'):
                            for name in chosen:
                                try: results[name]=float(predict(get_model(name),x)[0])
                                except Exception as exc: errs.append(f'{name}: {type(exc).__name__}: {exc}')
                        st.session_state.predictions={'run':run,'chosen':tuple(chosen),'record':(record['source'],record['collected_at'],record['info'].get('full_name')),'scores':results,'errors':errs}
                    state=st.session_state.get('predictions',{})
                    if state.get('run')==run and state.get('chosen')==tuple(chosen) and state.get('record')==(record['source'],record['collected_at'],record['info'].get('full_name')):
                        for err in state['errors']: st.error(err)
                        scores=state['scores']; cols=st.columns(max(1,len(scores)))
                        for col,(name,score) in zip(cols,scores.items()): col.metric(name,f'{score:.4f}')
                        if scores:
                            import matplotlib.pyplot as plt
                            score_table = pd.DataFrame({'Popularity Score': scores})
                            st.markdown('#### So sánh điểm Popularity dự đoán')
                            fig = performance_figure(score_table, ['Popularity Score'], 'Popularity (0–1)', ['#2563EB'])
                            fig.axes[0].set_ylim(0, 1.12)
                            st.pyplot(fig, use_container_width=True); plt.close(fig)
                            st.caption('Mỗi cột là dự đoán của một mô hình, không phải xác suất thành công.')
                        if scores and train is not None:
                            y=train.popularity; q=y.quantile([.25,.5,.75]).to_numpy()
                            st.caption('Ngưỡng phân nhóm theo Q1/Q2/Q3 của tập Train 80%: '+', '.join(f'{v:.4f}' for v in q))
                            for name,score in scores.items():
                                label=['Thấp','Trung bình','Cao','Rất cao'][int(np.searchsorted(q,score,side='right'))]
                                st.write(f'**{name}: {label}** · {100*(y<=score).mean():.1f}% target Train không vượt điểm này.')
                        st.caption(f'Run: {run} · Refit: {reg.get("fit_rows","N/A")} dòng · Phiên bản môi trường: xem Metadata thực nghiệm. Ngày huấn luyện chưa được ghi trong registry gốc.')
                        if scores and train is not None:
                            explain_name=st.selectbox('Mô hình cần giải thích',list(scores))
                            if st.button('Giải thích dự đoán'):
                                with st.spinner('Đang kiểm tra độ nhạy của pipeline...'):
                                    try:
                                        explanation=local_explanation(get_model(explain_name),x,train).head(10)
                                    except Exception as exc:
                                        st.error(f'Không thể giải thích: {type(exc).__name__}: {exc}')
                                        explanation=pd.DataFrame()
                                    if explanation.empty:
                                        st.info('Không có đặc trưng đủ dữ liệu để giải thích.')
                                    else:
                                        import matplotlib.pyplot as plt
                                        fig = explanation_figure(explanation)
                                        st.pyplot(fig, use_container_width=True); plt.close(fig)
                                        st.dataframe(explanation.rename(columns={'feature':'Đặc trưng','delta':'Delta','reference':'Median/Mode Train','actual':'Repository'}).astype({'Median/Mode Train':str,'Repository':str}),hide_index=True,use_container_width=True)
                                st.caption('Delta = điểm gốc − điểm khi thay một feature bằng median/mode Train. Dấu dương: giá trị hiện tại cho điểm cao hơn mốc tham chiếu. Không phải SHAP, không cộng dồn, không chứng minh nhân quả; không bao gồm text, có thể phá vỡ quan hệ giữa các tỷ lệ và biến đếm.')
                        elif scores: st.info('Cần dataset khớp hash và split manifest để giải thích theo Train.')
    with tabs[3]:
        st.subheader('Model Performance')
        st.caption('CV/Holdout của mô hình fit Train 80%; artifact phục vụ demo đã refit 100%. Không phải đánh giá trực tiếp artifact trên dữ liệu mới.')
        path=od/'tables'/'03_holdout_metrics.csv'
        rows=[]
        for name in names:
            p=md/f'{name}.json'
            if p.exists():
                try: card=read_json(p)
                except (OSError,ValueError):
                    st.warning(f'Không đọc được model card {name}.json.'); continue
                if card.get('run_id')!=run: continue
                cv=card.get('cv_record',{}); hold=card.get('holdout_record',{})
                rows.append({'model':name,'CV R²':cv.get('cv_r2'),'Test R²':hold.get('test_r2',hold.get('r2')),'Test MAE':hold.get('test_mae',hold.get('mae')),'CV gap':cv.get('gap_cv')})
        if rows:
            import matplotlib.pyplot as plt
            table=pd.DataFrame(rows).set_index('model').apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
            table=table.reindex([n for n in names if n in table.index])
            if len(table) != len(names): st.warning('Một số model card còn thiếu hoặc khác run_id.')
            st.markdown('#### Bảng 1 · Kết quả đánh giá 5 mô hình đã chọn')
            st.caption('CV R²: trung bình R² validation qua 5 fold. Test R² và Test MAE: trên Holdout 20%. CV gap: trung bình độ lệch tuyệt đối Train–Validation.')
            # Keep the same model ordering as the registry/table (locked before Holdout).
            st.dataframe(table.style.format('{:.4f}', na_rep='—'),use_container_width=True)
            charts = [
                ('01 · So sánh CV R² và Test R²', ['CV R²','Test R²'], 'R²', ['#2563EB','#E58A28'], (.65,'Ngưỡng mục tiêu R² = 0.65'),
                 'Hai cột đứng cạnh nhau; R² càng cao càng tốt. Không cộng CV R² và Test R². Đường đứt là cận dưới mục tiêu (yêu cầu > 0.65).'),
                ('02 · So sánh Test MAE', ['Test MAE'], 'MAE', ['#0F766E'], (.35,'Cận trên MAE = 0.35'),
                 'MAE càng thấp càng tốt. Đây là sai số tuyệt đối trung bình trên Holdout, theo thang popularity 0–1; mục tiêu 0 < MAE < 0.35.'),
                ('03 · So sánh Overfitting Gap (CV)', ['CV gap'], 'CV gap', ['#8055B5'], (.10,'Ngưỡng ưu tiên gap = 0.10'),
                 'Gap = trung bình |R² Train − R² Validation| qua 5 fold. Gap nhỏ thường tốt hơn, nhưng cần xem cùng R² để nhận diện nguy cơ underfitting. Ngưỡng 0.10 là ngưỡng ưu tiên trong cấu hình thực nghiệm, không phải chuẩn chung.')
            ]
            for title, keys, ylabel, colors, target, explanation in charts:
                st.markdown(f'#### {title}')
                fig = performance_figure(table, keys, ylabel, colors, target, title=title)
                if fig is None: st.info('Chưa có số liệu hợp lệ cho biểu đồ này.')
                else:
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
                st.caption(explanation)
            r2 = table['Test R²'].dropna(); mae = table['Test MAE'].dropna(); gap = table['CV gap'].dropna()
            st.markdown('#### Nhận xét từ kết quả thực nghiệm')
            if not r2.empty: st.write(f"Test R² cao nhất: **{r2.idxmax()}** ({r2.max():.4f}). " + ('Chưa có mô hình nào trong bảng vượt 0.65 trên Test.' if r2.max() <= .65 else 'Cần đối chiếu đầy đủ các ngưỡng mục tiêu và CV.'))
            if not mae.empty: st.write(f'Test MAE thấp nhất: **{mae.idxmin()}** ({mae.min():.4f}).')
            if not gap.empty: st.write(f'CV gap nhỏ nhất: **{gap.idxmin()}** ({gap.min():.4f}). Gap nhỏ không đồng nghĩa mô hình tốt nhất nếu R² thấp.')
            cv=table['CV R²'].dropna()
            if not cv.empty: st.write(f'CV R² cao nhất: **{cv.idxmax()}** ({cv.max():.4f}).')
            if not mae.empty:
                st.write(f'Đạt mục tiêu Test MAE (0 < MAE < 0.35): **{int(((mae>0)&(mae<.35)).sum())}/{len(mae)}** mô hình có số liệu.')
            if not gap.empty:
                st.write(f'Đạt ngưỡng CV gap ưu tiên (≤ 0.10): **{int(((gap>=0)&(gap<=.10)).sum())}/{len(gap)}** mô hình có số liệu.')
            st.caption('Gap thấp không tự chứng minh good fitting; R² Train/CV thấp có thể gợi ý underfitting. Các nhận xét Holdout chỉ đánh giá sau khi đã chốt mô hình bằng CV; không dùng để xếp hạng lại Top 5.')
        else: st.warning('Thiếu model card JSON; không tự tạo số liệu đánh giá.')
        if path.exists():
            with st.expander('Toàn bộ kết quả Holdout'): st.dataframe(pd.read_csv(path),hide_index=True,use_container_width=True)
        with st.expander('Metadata thực nghiệm'): st.json(manifest or reg)
        st.caption('Không khẳng định đạt ngưỡng R² > 0.65 nếu kết quả thực tế chưa đạt. Dữ liệu live có thể khác snapshot.')


if __name__=='__main__':
    main()
