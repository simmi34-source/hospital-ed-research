from pathlib import Path
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, IsolationForest, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title='Hospital ED Research Lab', page_icon='🏥', layout='wide')

st.markdown('''<style>
.stApp{background:#f4f7fb;color:#17243b}.block-container{padding-top:1.5rem;max-width:1500px}
[data-testid="stMetric"]{background:white;border:1px solid #e3eaf3;padding:15px;border-radius:12px}
section[data-testid="stSidebar"]{background:#10233f}
section[data-testid="stSidebar"] *{color:#f4f7fb!important}
h1,h2,h3{color:#142b4b}
</style>''', unsafe_allow_html=True)

ROOT = Path(__file__).resolve().parent
SYN_PATH = ROOT / 'data' / 'hospital_ed_admissions.csv'
REAL_PATHS = [ROOT/'data'/'real'/'california_ed_encounters.csv', ROOT/'data'/'california_ed_encounters.csv']

@st.cache_data
def load_synthetic():
    if not SYN_PATH.exists(): return pd.DataFrame()
    d = pd.read_csv(SYN_PATH, parse_dates=['date'])
    d['date'] = pd.to_datetime(d['date'], errors='coerce')
    d = d.dropna(subset=['date','admissions']).sort_values('date').copy()
    d['admissions'] = pd.to_numeric(d['admissions'], errors='coerce')
    d = d.dropna(subset=['admissions'])
    if 'staff_required_estimate' not in d: d['staff_required_estimate'] = np.ceil(d.admissions/8)
    d['weekday_num'] = d.date.dt.dayofweek
    d['month'] = d.date.dt.month
    d['day_of_year'] = d.date.dt.dayofyear
    d['lag_1'] = d.admissions.shift(1)
    d['lag_7'] = d.admissions.shift(7)
    d['rolling_7'] = d.admissions.shift(1).rolling(7).mean()
    return d

@st.cache_data
def load_real(path_string):
    d = pd.read_csv(path_string)
    required = {'year','facility_name','county_name','type','count'}
    if not required.issubset(d.columns): return pd.DataFrame(), f'Missing columns: {required-set(d.columns)}'
    d['year'] = pd.to_numeric(d.year, errors='coerce')
    d['count'] = pd.to_numeric(d['count'], errors='coerce')
    d = d.dropna(subset=['year','count']).copy()
    d['year'] = d.year.astype(int)
    return d, None

def metric_row(data):
    a,b,c,d = st.columns(4)
    a.metric('Total admissions',f"{data.admissions.sum():,.0f}")
    b.metric('Daily mean',f"{data.admissions.mean():.1f}")
    c.metric('Peak day',f"{data.admissions.max():,.0f}")
    d.metric('Records',f'{len(data):,}')

def fig_download(fig, name):
    import io
    buf=io.BytesIO(); fig.savefig(buf,format='png',dpi=180,bbox_inches='tight')
    st.download_button('Download chart (PNG)',buf.getvalue(),name,mime='image/png')

syn=load_synthetic()
real_path=next((p for p in REAL_PATHS if p.exists()),None)
real,real_error=(load_real(str(real_path)) if real_path else (pd.DataFrame(),'Real California file not found in data/real/.'))

st.title('🏥 Hospital Emergency Department | Research & Analytics Lab')
st.caption('Time-series analysis, predictive modelling and public-data exploration. Educational research only; not a clinical staffing or operational decision tool.')
with st.sidebar:
    st.header('Research controls')
    st.write('**Synthetic dataset**')
    if not syn.empty:
        min_d,max_d=syn.date.min().date(),syn.date.max().date()
        dates=st.date_input('Date range',value=(min_d,max_d),min_value=min_d,max_value=max_d)
    else: dates=None
    st.divider()
    st.caption('Real public dataset: California annual facility-level ED encounters, if present.')

if syn.empty:
    st.error('Synthetic dataset missing. Put hospital_ed_admissions.csv inside the data folder and run generate_data.py.')
    st.stop()
if isinstance(dates,tuple) and len(dates)==2:
    view=syn[(syn.date.dt.date>=dates[0])&(syn.date.dt.date<=dates[1])].copy()
else: view=syn.copy()
if view.empty: st.warning('No records in selected date range.'); st.stop()

pages=st.tabs(['Overview','Time-series & Statistics','ML Forecast Lab','Anomaly Detection','Surge Scenarios','Real California Data','Data Quality & Export'])
with pages[0]:
    metric_row(view)
    st.subheader('Daily admissions and 7-day moving average')
    fig,ax=plt.subplots(figsize=(13,4)); ax.plot(view.date,view.admissions,alpha=.4,label='Daily admissions'); ax.plot(view.date,view.admissions.rolling(7).mean(),lw=2,label='7-day average'); ax.legend(); ax.grid(alpha=.2); st.pyplot(fig); plt.close(fig)
    c1,c2=st.columns(2)
    with c1:
        st.subheader('Average admissions by weekday')
        w=view.groupby(view.date.dt.day_name()).admissions.mean().reindex(['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'])
        fig,ax=plt.subplots(figsize=(7,3)); w.plot(kind='bar',ax=ax); ax.set_ylabel('Mean admissions'); ax.tick_params(axis='x',rotation=35); st.pyplot(fig); plt.close(fig)
    with c2:
        st.subheader('Monthly pattern')
        m=view.groupby(view.date.dt.month).admissions.mean()
        fig,ax=plt.subplots(figsize=(7,3)); m.plot(marker='o',ax=ax); ax.set_xlabel('Month'); ax.set_ylabel('Mean admissions'); ax.grid(alpha=.2); st.pyplot(fig); plt.close(fig)
with pages[1]:
    st.subheader('Time-series diagnostics')
    series=view.set_index('date').admissions.asfreq('D').interpolate()
    c1,c2=st.columns(2)
    with c1:
        st.write('**Rolling statistics**')
        fig,ax=plt.subplots(figsize=(7,3)); ax.plot(series.index,series,label='Daily'); ax.plot(series.rolling(7).mean(),label='7-day mean'); ax.plot(series.rolling(30).mean(),label='30-day mean'); ax.legend(); ax.grid(alpha=.2); st.pyplot(fig); plt.close(fig)
    with c2:
        st.write('**Distribution**')
        fig,ax=plt.subplots(figsize=(7,3)); ax.hist(series.dropna(),bins=25); ax.set_xlabel('Admissions'); ax.set_ylabel('Frequency'); st.pyplot(fig); plt.close(fig)
    try:
        from statsmodels.tsa.stattools import adfuller
        result=adfuller(series.dropna())
        st.write(f'**ADF statistic:** {result[0]:.4f} | **p-value:** {result[1]:.5f}')
        st.caption('At a 5% significance level, p < 0.05 is evidence against a unit root; this is not proof of all stationarity assumptions.')
    except Exception as e: st.warning(f'ADF test unavailable: {e}')
    try:
        from statsmodels.tsa.seasonal import seasonal_decompose
        period=st.selectbox('Decomposition period', [7,30,365], index=0)
        if len(series)>=period*2:
            dec=seasonal_decompose(series,model='additive',period=period)
            fig=dec.plot(); fig.set_size_inches(12,7); st.pyplot(fig); plt.close(fig)
        else: st.info(f'Need at least {period*2} daily observations for this decomposition.')
    except Exception as e: st.info(f'Decomposition unavailable: {e}')
with pages[2]:
    st.subheader('Chronological ML backtesting')
    st.caption('Models use earlier dates for training and the final chronological segment for testing; no random shuffle.')
    model_name=st.selectbox('Model',['Random Forest','Gradient Boosting','Decision Tree','Linear Regression'])
    test_pct=st.slider('Test-set size (%)',15,35,20)
    base=syn[['date','admissions','weekday_num','month','day_of_year','lag_1','lag_7','rolling_7']].dropna().copy()
    features=['weekday_num','month','day_of_year','lag_1','lag_7','rolling_7']
    split=max(30,int(len(base)*(1-test_pct/100)))
    train,test=base.iloc[:split],base.iloc[split:]
    models={'Random Forest':RandomForestRegressor(n_estimators=250,min_samples_leaf=2,random_state=42),'Gradient Boosting':GradientBoostingRegressor(random_state=42),'Decision Tree':DecisionTreeRegressor(max_depth=6,random_state=42),'Linear Regression':make_pipeline(StandardScaler(),LinearRegression())}
    model=models[model_name]; model.fit(train[features],train.admissions); pred=model.predict(test[features]); pred=np.maximum(0,pred)
    mae=mean_absolute_error(test.admissions,pred); rmse=np.sqrt(mean_squared_error(test.admissions,pred)); mape=np.mean(np.abs((test.admissions-pred)/np.maximum(test.admissions,1)))*100; r2=r2_score(test.admissions,pred)
    a,b,c,d=st.columns(4); a.metric('MAE',f'{mae:.2f}'); b.metric('RMSE',f'{rmse:.2f}'); c.metric('MAPE',f'{mape:.1f}%'); d.metric('R²',f'{r2:.3f}')
    result=test[['date','admissions']].copy(); result['prediction']=pred; result['error']=result.admissions-result.prediction
    fig,ax=plt.subplots(figsize=(12,4)); ax.plot(result.date,result.admissions,label='Actual'); ax.plot(result.date,result.prediction,label='Predicted'); ax.legend(); ax.grid(alpha=.2); st.pyplot(fig); plt.close(fig)
    st.dataframe(result,use_container_width=True); st.download_button('Download predictions CSV',result.to_csv(index=False).encode(), 'model_predictions.csv','text/csv')
    st.caption('Performance is measured on this synthetic dataset and is not evidence of performance on real hospitals.')
with pages[3]:
    st.subheader('Unusual-demand screening')
    method=st.radio('Detection method',['IQR','Z-score','Isolation Forest'],horizontal=True)
    x=view[['date','admissions']].copy()
    if method=='IQR':
        q1,q3=x.admissions.quantile([.25,.75]); bound=q3+1.5*(q3-q1); x['anomaly']=x.admissions>bound; st.caption(f'Upper IQR threshold: {bound:.2f}')
    elif method=='Z-score':
        z=(x.admissions-x.admissions.mean())/x.admissions.std(ddof=0); x['anomaly']=z.abs()>3; st.caption('Flagged when absolute z-score exceeds 3.')
    else:
        x['anomaly']=IsolationForest(contamination=.03,random_state=42).fit_predict(x[['admissions']])==-1; st.caption('Isolation Forest contamination is set to 3% for this exploratory view.')
    st.metric('Flagged days',int(x.anomaly.sum()))
    fig,ax=plt.subplots(figsize=(12,4)); ax.plot(x.date,x.admissions,label='Admissions'); ax.scatter(x.loc[x.anomaly,'date'],x.loc[x.anomaly,'admissions'],color='red',label='Flagged'); ax.legend(); ax.grid(alpha=.2); st.pyplot(fig); plt.close(fig)
    st.dataframe(x[x.anomaly].sort_values('admissions',ascending=False),use_container_width=True)
with pages[4]:
    st.subheader('Demand surge what-if simulator')
    latest=float(view.admissions.mean()); uplift=st.slider('Demand uplift scenario (%)',0,50,20,5); ratio=st.slider('Illustrative admissions per staff unit',4,16,8)
    projected=latest*(1+uplift/100); staff=np.ceil(projected/ratio)
    a,b,c=st.columns(3); a.metric('Selected-period average',f'{latest:.1f}'); b.metric('Scenario demand',f'{projected:.1f}',f'+{uplift}%'); c.metric('Illustrative staff units',f'{staff:.0f}')
    st.warning('This is a mathematical scenario only. The ratio is user-selected and is not a clinical staffing standard or operational recommendation.')
    scen=pd.DataFrame({'Scenario':['Baseline','+10%','+20%','+30%'],'Demand':[latest,latest*1.1,latest*1.2,latest*1.3]}); scen['Illustrative staff units']=np.ceil(scen.Demand/ratio); st.dataframe(scen,use_container_width=True)
with pages[5]:
    st.subheader('California public annual ED encounters')
    if real_path is None: st.warning('Real dataset is not inside this uploaded ZIP. Keep your downloaded file at data/real/california_ed_encounters.csv and restart the app.'); st.code('data/real/california_ed_encounters.csv')
    elif real_error: st.error(real_error)
    elif real.empty: st.warning('No usable records in the real dataset.')
    else:
        st.caption('Source file: california_ed_encounters.csv | Annual facility-level aggregates, not daily or patient-level records.')
        years=sorted(real.year.unique()); yr=st.select_slider('Year range',options=years,value=(years[0],years[-1])); r=real[real.year.between(yr[0],yr[1])]
        kinds=sorted(r.type.dropna().unique()); chosen=st.multiselect('Encounter type',kinds,default=kinds)
        r=r[r.type.isin(chosen)]
        a,b,c,d=st.columns(4); a.metric('Total reported encounters',f'{r["count"].sum():,.0f}'); b.metric('Hospitals',f'{r.facility_name.nunique():,}'); c.metric('Counties',f'{r.county_name.nunique():,}'); d.metric('Years',f'{r.year.nunique()}')
        trend=r.groupby(['year','type'])['count'].sum().unstack(fill_value=0)
        st.write('**Annual encounters by type**'); st.line_chart(trend)
        col1,col2=st.columns(2)
        with col1:
            st.write('**Top facilities by reported encounters**'); top=r.groupby(['facility_name','county_name'])['count'].sum().sort_values(ascending=False).head(15).reset_index(); st.dataframe(top,use_container_width=True)
        with col2:
            st.write('**County totals**'); county=r.groupby('county_name')['count'].sum().sort_values(ascending=False).head(15); st.bar_chart(county)
        st.download_button('Download filtered California data',r.to_csv(index=False).encode(),'california_ed_filtered.csv','text/csv')
        st.info('ED_Admit and ED_Visit are separate categories in the source. Do not add or interpret them as unique patients without source definitions.')
with pages[6]:
    st.subheader('Data validation and export')
    checks=pd.DataFrame({'Check':['Rows','Duplicate full rows','Missing values','Date range','Negative admissions'],'Result':[len(syn),int(syn.duplicated().sum()),int(syn.isna().sum().sum()),f'{syn.date.min().date()} to {syn.date.max().date()}',int((syn.admissions<0).sum())]})
    st.dataframe(checks,use_container_width=True)
    st.write('**Synthetic dataset preview**'); st.dataframe(view.head(100),use_container_width=True)
    st.download_button('Download selected synthetic data CSV',view.to_csv(index=False).encode(),'hospital_ed_selected.csv','text/csv')
    st.download_button('Download validation summary CSV',checks.to_csv(index=False).encode(),'data_quality_summary.csv','text/csv')

st.divider(); st.caption('Hospital ED Research Lab | Academic demonstration | Synthetic and public aggregate data must be interpreted separately.')
