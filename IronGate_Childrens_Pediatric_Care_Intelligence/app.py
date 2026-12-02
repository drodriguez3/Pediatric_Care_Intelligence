import streamlit as st
import pandas as pd
from engine import build,search,analyze,SPECIALTIES
st.set_page_config(page_title='IronGate | Pediatric Care Intelligence',layout='wide')
@st.cache_resource
def load(): return build()
e,d,m,reg=load()
st.title('Pediatric Care Intelligence'); st.caption("Prepared for Children's Health • IronGate Data Solutions LLC • Independent demonstration")
st.info('Improve patient access. Predict demand. Optimize care coordination. | Entirely synthetic data; not for clinical decisions.')
page=st.sidebar.radio('Explore',['Executive Overview','Ask Your Data','Ask Your Knowledge','Predictive Intelligence','AI Pediatric Care Copilot','Technology & Value']); fac=st.sidebar.selectbox('Facility',['All']+sorted(e.facility.unique())); sp=st.sidebar.selectbox('Specialty',['All']+SPECIALTIES); E=e.copy(); E=E if fac=='All' else E[E.facility==fac]; E=E if sp=='All' else E[E.specialty==sp]
if page=='Executive Overview':
 c=st.columns(4); c[0].metric('Appointments',f'{len(E):,}'); c[1].metric('Missed rate',f'{E.missed.mean():.1%}'); c[2].metric('Mean booking lead time',f'{E.lead_days.mean():.1f} days'); c[3].metric('Unique patients',f'{E.patient.nunique():,}'); st.line_chart(E.set_index('date').resample('MS').missed.agg(['size','sum']).rename(columns={'size':'Appointments','sum':'Missed'})); st.dataframe(analyze('specialty',E))
elif page in ['Ask Your Data','AI Pediatric Care Copilot']:
 q=st.text_input('Ask about appointment volume, missed rates or booking lead times','Which specialties have the highest missed appointment rate?'); st.dataframe(analyze(q,E)); st.caption('Simulated Cortex Analyst: keyword routing, not unrestricted SQL or an LLM.');
 if page.startswith('AI'):
  st.subheader('Related guidance'); hits=search(q+' missed visits waitlist');
  for (_,t,b),s in hits: st.markdown('**'+t+'**'); st.write(b)
  st.write('Review access trends with scheduling leadership; offer supportive outreach rather than restricting access.')
elif page=='Ask Your Knowledge':
 q=st.text_input('Search fictional guidance','appointment reminders'); hits=search(q)
 if not hits: st.write('No matching guidance.')
 for (i,t,b),s in hits: st.markdown(f'**{i} · {t}**'); st.write(b); st.caption(f'Similarity {s:.2f}')
 st.caption('Fictional guidance; simulated Cortex Search.')
elif page=='Predictive Intelligence':
 c=st.columns(4); c[0].metric('Missed visit AUC',f'{m["auc"]:.3f}'); c[1].metric('Brier',f'{m["brier"]:.3f}'); c[2].metric('Demand MAE',f'{m["mae"]:.2f}'); c[3].metric('Baseline MAE',f'{m["baseline"]:.2f}'); st.caption('Network-wide chronological holdout July–December 2025. Synthetic results only.')
 threshold=st.slider('Illustrative outreach threshold',0.,1.,.4); queue=E[E.risk>=threshold]; st.write(f'{len(queue):,} held-out appointments above threshold'); st.dataframe(queue[['date','facility','specialty','lead_days','risk']].sort_values('risk',ascending=False).head(100)); st.subheader('Illustrative 14-day specialty forecast (all facilities)'); future=pd.DataFrame([(date,s) for date in pd.date_range('2026-01-01',periods=14) for s in SPECIALTIES],columns=['date','specialty']); future['day']=future.date.dt.dayofweek; future['month']=future.date.dt.month; future['code']=future.specialty.map({s:i for i,s in enumerate(SPECIALTIES)}); future['forecast']=reg.predict(future[['day','month','code']]).clip(0); future=future if sp=='All' else future[future.specialty==sp]; st.line_chart(future.pivot(index='date',columns='specialty',values='forecast')); st.caption('Forecast is illustrative, not current; facility filter does not apply to forecast.')
else:
 st.header('Bring AI to your data. Not your data to AI.'); st.markdown('**Save time. Reduce costs. Minimize security risks.**'); st.table(pd.DataFrame({'Demo':['Keyword analytics','TF-IDF retrieval','Predictive ML','Combined workflow','Streamlit'],'Enterprise target':['Cortex Analyst','Cortex Search','Snowpark ML','Cortex Agents','Streamlit in Snowflake']})); n=st.number_input('Annual appointments',min_value=0,value=100000); rate=st.slider('Missed appointment rate (%)',0,100,15); reduction=st.slider('Relative reduction (%)',0,100,10); value=st.number_input('Illustrative value per recovered visit ($)',min_value=0,value=100); st.metric('Illustrative annual gross value',f'${n*rate/100*reduction/100*value:,.0f}'); st.caption('Scenario only; not validated savings.'); st.write('IronGate Data Solutions LLC | info@irongatedatasolutions.com')
