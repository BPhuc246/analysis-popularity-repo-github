from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'processed'
OUT = ROOT / 'outputs'
BLUE, TEAL = '#2563eb', '#0d9488'
st.set_page_config(page_title='GitHub Analytics', layout='wide', initial_sidebar_state='expanded')
st.markdown('''<style>
[data-testid="stSidebar"] {background:#111e32;}
[data-testid="stSidebar"] :is(p,label,h1,h2,h3,span,small) {color:#cbd5e1;}
[data-testid="stSidebar"] [data-testid="stRadio"] label {padding:7px;border-radius:6px;}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {background:#2563eb;}
[data-testid="stMetric"] {background:white;border:1px solid #e2e8f0;border-radius:9px;padding:16px;}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius:9px;background:white;}
.block-container {padding-top:2rem;max-width:1500px;}
[data-testid="stSidebar"] button {background:#23344D;color:#E2E8F0;border:1px solid #334155;min-height:42px;}
[data-testid="stSidebar"] button[kind="primary"] {background:#2563EB;color:white;}
[data-testid="stSidebar"] button:hover {border-color:#93C5FD;}
[data-testid="stSidebar"] [data-baseweb="select"] span {color:#172033;}
[data-testid="stHeader"] {background:#F1F5F9;}
.block-container {padding-top:4.5rem;max-width:1500px;}
[data-testid="stMain"] [data-testid="stCaptionContainer"] p {color:#475569;opacity:1;}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {color:#CBD5E1;opacity:1;}
</style>''', unsafe_allow_html=True)

@st.cache_data
def load(path):
    return pd.read_csv(path)

def table(name):
    p=OUT/'tables'/f'{name}.csv'
    if p.exists():
        x=load(p); st.dataframe(x.rename(columns={'Unnamed: 0':'Variable'}),use_container_width=True,hide_index=True)
    else: st.warning(f'Missing: {p.name}')

def picture(name):
    p=OUT/'figures'/f'{name}.png'
    if p.exists(): st.image(str(p),use_container_width=True)
    else: st.warning(f'Missing: {p.name}')

def heading(title, description):
    st.title(title); st.caption(description); st.caption(f"Filtered repositories: {len(d):,} / {len(clean):,}. Saved notebook outputs use the full dataset.")

def plot(series, title, hist=False):
    fig, ax=plt.subplots(figsize=(6,3.1),layout='constrained')
    if hist: ax.hist(series.dropna(),bins=24,color=BLUE,edgecolor='white'); ax.set_ylabel('Repositories'); ax.set_xlabel('Popularity')
    else: series.sort_values().plot.barh(ax=ax,color=TEAL); ax.set_xlabel('Repositories')
    ax.set_title(title,loc='left',fontsize=12); ax.spines[['top','right']].set_visible(False); ax.grid(axis='x' if not hist else 'y',alpha=.15); ax.set_axisbelow(True)
    st.pyplot(fig); plt.close(fig)

pages=['Overview','Data Quality','Descriptive Statistics','Numerical Analysis','Categorical Analysis','Topics & Text','Correlation Analysis','Visualization Gallery','Clustering & ANOVA','Conclusions']
# Lucide SVG paths, embedded locally (no CDN required).
icons=['<rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/>','<path d="M12 22s8-4 8-11V5l-8-3-8 3v6c0 7 8 11 8 11"/><path d="m9 12 2 2 4-4"/>','<path d="M3 3v18h18M8 16v-5m5 5V6m5 10v-8"/>','<path d="M3 12h18M12 3v18"/><circle cx="12" cy="12" r="9"/>','<rect x="3" y="3" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/>','<path d="M4 6h16M4 12h16M4 18h10"/>','<path d="M3 3v18h18"/><circle cx="8" cy="15" r="1"/><circle cx="13" cy="10" r="1"/><circle cx="18" cy="6" r="1"/>','<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8" cy="8" r="2"/><path d="m3 18 6-6 4 4 4-5 4 4"/>','<circle cx="6" cy="6" r="3"/><circle cx="18" cy="6" r="3"/><circle cx="12" cy="18" r="3"/>','<path d="M6 3h12v18H6zM9 8h6m-6 4h6m-6 4h4"/>']
with st.sidebar:
    st.markdown('### GitHub Analytics')
    st.caption('IE313 · EDA Dashboard')
    if 'page' not in st.session_state: st.session_state.page=pages[0]
    for i,p in enumerate(pages):
        a,b=st.columns([1,8],vertical_alignment='center')
        a.markdown(f'<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#cbd5e1" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">{icons[i]}</svg>',unsafe_allow_html=True)
        if b.button(p,key=f'nav{i}',type='primary' if st.session_state.page==p else 'secondary',use_container_width=True): st.session_state.page=p; st.rerun()
    st.divider()
    st.caption('Snapshot · EDA only')
page=st.session_state.page
try:
    clean=load(DATA/'github_clean.csv'); features=load(DATA/'github_features.csv')
    raw=load(ROOT/'data/raw/github_repos_chua_chuan_hoa_raw.csv')
except (FileNotFoundError,ValueError) as e:
    st.error(str(e)); st.stop()
clean=clean.assign(primary_language=clean.primary_language.fillna('Unknown'),license_key=clean.license_key.fillna('Unknown'))
with st.sidebar:
    def reset():
        st.session_state.langs=[]; st.session_state.licenses=[]; st.session_state.pop=(0.,1.)
    st.button('Reset filters',on_click=reset)
    langs=st.multiselect('Language',sorted(clean.primary_language.unique()),key='langs')
    licenses=st.multiselect('License',sorted(clean.license_key.unique()),key='licenses')
    lo,hi=st.slider('Popularity',0.,1.,(0.,1.),key='pop')
d=clean[clean.popularity.between(lo,hi)]
if langs: d=d[d.primary_language.isin(langs)]
if licenses: d=d[d.license_key.isin(licenses)]

if d.empty: st.warning('No repositories match the filters. Static outputs remain full-dataset results.')
if page=='Overview':
    heading('Repository Popularity','Exploratory Data Analysis · Updated dataset')
    for c,(label,value) in zip(st.columns(4),[('Raw repositories',f'{len(raw):,}'),('Clean repositories',f'{len(clean):,}'),('Mean popularity',f'{d.popularity.mean():.3f}' if len(d) else 'N/A'),('Visualizations',len(list((OUT/'figures').glob('viz_*.png'))))]): c.metric(label,value)
    a,b=st.columns(2)
    with a:
        with st.container(border=True):
            plot(d.popularity,'Popularity distribution',True); st.caption('Distribution of snapshot popularity for selected repositories.')
    with b:
        with st.container(border=True):
            if d.primary_language.nunique()>1: plot(d.primary_language.value_counts().head(5),'Top programming languages')
            else: st.info('Language comparison requires at least two languages.')
            st.caption('Repository counts, not a ranking of language quality.')
    with st.container(border=True):
        st.subheader('Key findings'); st.markdown(f'- {len(clean):,} clean repositories from {len(raw):,} raw records.\n- Popularity combines percentile ranks of stars and forks.\n- Correlation does not imply causation; fit preprocessing within training folds.')
elif page=='Data Quality':
    heading(page,'Raw, clean and feature datasets · full dataset')
    table('overview'); table('provided_quality'); table('schema_clean')
elif page=='Descriptive Statistics':
    heading(page,'Summary statistics and outliers · full dataset'); table('descriptive'); picture('numeric_size_kb'); picture('numeric_commits_last_90_days')
elif page=='Numerical Analysis':
    heading(page,'Compare raw, Log1p, MinMax, Z-score and Robust · full dataset')
    method=st.selectbox('Transformation',['raw','log1p','minmax','zscore','robust']); picture('scaling_'+method); table('scaling_skew'); st.caption('Scaling does not eliminate all outliers; no universally best scaler.')
elif page=='Categorical Analysis':
    heading(page,'Languages and licenses · filtered dataset')
    col=st.selectbox('Variable',['primary_language','license_key'])
    if d[col].nunique()>1: plot(d[col].value_counts().head(10),col)
    else: st.info('At least two categories are required for comparison.')
    st.dataframe(d.groupby(col).popularity.agg(['count','mean','median']),use_container_width=True)
elif page=='Topics & Text':
    heading(page,'Token coverage and sparse encodings · full dataset')
    token=st.selectbox('Encoding',['topics','languages','description','onehot']); picture('tokens_'+token); table('tokens_'+token); st.caption('Nonzero document counts are not causal effects on popularity.')
elif page=='Correlation Analysis':
    heading(page,'Pearson and Spearman · full dataset'); picture('correlation'); picture('heatmap'); table('correlation'); st.caption('Associations are descriptive, not causal.')
elif page=='Visualization Gallery':
    heading(page,'25 Matplotlib charts · full dataset')
    groups=['Distribution','Correlation','Comparison','Part-to-whole','Evolution']; group=st.selectbox('Chart group',groups); start=groups.index(group)*5+1
    titles=['Popularity histogram','Size histogram','Recent commits histogram','Total commits histogram','Age histogram','Size vs popularity','Recent commits vs popularity','Age vs popularity','Topics vs popularity','Subscribers vs popularity','Language mean popularity','License mean popularity','Issues mean popularity','Wiki mean popularity','README mean popularity','Language composition','License composition','Issues composition','Wiki composition','README composition','Creation year count','Creation year popularity','Creation year stars','Last push year count','Last push year popularity']
    for i in range(start,start+5):
        with st.container(border=True):
            st.subheader(f'{i:02d}. {titles[i-1]}'); picture(f'viz_{i:02d}'); notes=OUT/'tables/visualization_notes.csv'
            if notes.exists():
                rows=load(notes); st.caption(rows.loc[rows['chart']==f'viz_{i:02d}','note'].iloc[0])
            else: st.caption('Full snapshot; see notebook 07.')
elif page=='Clustering & ANOVA':
    heading(page,'Exploratory clustering and group differences · full dataset'); st.subheader('K-means'); table('clusters'); table('cluster_selection'); picture('cluster_pca'); st.subheader('ANOVA'); table('anova'); table('anova_groups'); st.caption('Statistical significance does not imply a large effect or causality.')
else:
    heading(page,'Summary and modeling recommendations · full dataset'); p=OUT/'reports/REPORT.md'
    if p.exists(): st.markdown(p.read_text(encoding='utf-8'))
    else: st.warning('Run notebook 09_summary to generate REPORT.md.')
