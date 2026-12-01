import html
import io
import os
import httpx
import pandas as pd
import streamlit as st
from toxicity.core import LABELS
from toxicity.evaluation import threshold_curve

st.set_page_config(page_title='Guardrail | Moderation workbench',page_icon='◈',layout='wide')
st.markdown('''<style>.stApp{background:#0c1524}h1,h2,h3{letter-spacing:-.04em}
[data-testid="stMetric"]{background:#152439;padding:18px;border-radius:14px;border:1px solid #26425d}
</style>''',unsafe_allow_html=True)
st.caption('GUARDRAIL / MODERATION OPERATIONS')
st.title('Context matters. Review with care.')
st.write('An auditable workspace for moderation experiments, evaluation and human decisions.')
base=os.getenv('API_URL','http://127.0.0.1:8000')
key=st.sidebar.text_input('API or reviewer key',type='password',value=os.getenv('DASHBOARD_KEY',''))
page=st.sidebar.radio('Workspace',['Live tester','Bulk CSV','Threshold lab','Review & appeals','Analytics','Project status'])
st.sidebar.caption('Demo scores are rule fixtures, not calibrated probabilities. Human review is required.')


def request(method,path,**kwargs):
    try:
        r=httpx.request(method,base+path,headers={'X-API-Key':key},timeout=120,**kwargs)
        r.raise_for_status(); return r.json()
    except httpx.HTTPError as e:
        st.error('Request failed. Check service, key, permissions and input. '+str(e).split('For more information')[0])
        return None


def csv_safe(frame):
    # Neutralize spreadsheet formulas, including leading whitespace/control characters.
    return frame.map(lambda x:"'"+x if isinstance(x,str) and x.lstrip().startswith(('=','+','-','@')) else x)


if page=='Live tester':
    text=st.text_area('Post to inspect',value='You are an idiot.',height=140,max_chars=4000)
    language=st.selectbox('Language (caller supplied; choose unknown if unsure)',['unknown','en','hinglish','hi','other'])
    if st.button('Analyze post',type='primary'):
        r=request('POST','/v1/explain',json={'text':text,'language':None if language=='unknown' else language})
        if r:
            a,b,c=st.columns(3); a.metric('Decision',r['decision']); b.metric('Backend',r['mode']); c.metric('Cascade stage',r['stage'])
            st.caption('Suggested decision: '+r['suggested_decision']+' • Model: '+r['model_version'])
            st.bar_chart(pd.DataFrame({'score':r['scores']}))
            evidence=r['evidence']; source=r['evidence_text']; chunks=[]; end=0
            for hit in sorted(evidence,key=lambda x:x['start']):
                chunks.extend([html.escape(source[end:hit['start']]),'<mark>'+html.escape(source[hit['start']:hit['end']])+'</mark>']);end=hit['end']
            chunks.append(html.escape(source[end:]))
            st.markdown(''.join(chunks),unsafe_allow_html=True)
            st.caption(r['explanation_note']); st.json(r)
elif page=='Bulk CSV':
    st.info('Immediate mode keeps uploaded rows in this session. Durable jobs require opt-in text retention and a running worker.')
    upload=st.file_uploader('Upload CSV, up to 1 MB and 1,000 rows',type=['csv'])
    if upload:
        try:
            if upload.size>1000000: raise ValueError('File exceeds 1 MB')
            df=pd.read_csv(upload).fillna('')
            if not 0<len(df)<=1000: raise ValueError('Require 1–1,000 rows')
            column=st.selectbox('Text column',df.columns)
            language=st.selectbox('Language',['unknown','en','hinglish','hi','other'])
            mode=st.radio('Processing',['Immediate batch','Durable job'])
            if st.button('Process CSV'):
                if mode=='Durable job':
                    r=request('POST','/v1/jobs',json={'csv_text':df.to_csv(index=False),'text_column':column,'language':None if language=='unknown' else language})
                    if r: st.session_state['job_id']=r['job_id']
                else:
                    results=[]; progress=st.progress(0)
                    for i in range(0,len(df),50):
                        r=request('POST','/v1/predict/batch',json={'items':[{'text':str(x),'language':None if language=='unknown' else language} for x in df[column].iloc[i:i+50]]})
                        if not r: break
                        results.extend(r['results']);progress.progress(len(results)/len(df))
                    if len(results)==len(df):
                        out=df.add_prefix('original.').copy()
                        out['moderation.decision']=[r['decision'] for r in results]
                        out['moderation.reasons']=[';'.join(r['reason_codes']) for r in results]
                        for label in LABELS: out['moderation.'+label]=[r['scores'][label] for r in results]
                        st.session_state['bulk_output']=out
        except (ValueError,pd.errors.ParserError,UnicodeError) as e: st.error(str(e))
    if 'bulk_output' in st.session_state:
        st.dataframe(st.session_state['bulk_output'])
        st.download_button('Download safe CSV',csv_safe(st.session_state['bulk_output']).to_csv(index=False),'moderated.csv','text/csv')
    job_id=st.text_input('Durable job ID',st.session_state.get('job_id',''))
    if st.button('Refresh job') and job_id:
        r=request('GET','/v1/jobs/'+job_id)
        if r:
            st.progress(r['progress']/max(1,r['total']));st.write(r['status'])
            if 'rows' in r:
                out=pd.json_normalize(r['rows']);st.dataframe(out)
                st.download_button('Download job CSV',csv_safe(out).to_csv(index=False),'job.csv','text/csv')
elif page=='Threshold lab':
    st.write('Upload tuning-split predictions with label and score_label columns. This simulator does not change the live policy.')
    file=st.file_uploader('Tuning predictions',type=['csv'])
    label=st.selectbox('Label',LABELS); threshold=st.slider('Operating threshold',0.,1.,.5,.01)
    fp=st.number_input('False-positive cost',min_value=0,value=1);fn=st.number_input('False-negative cost',min_value=0,value=5)
    if file:
        try:
            df=pd.read_csv(file); y=df[label].fillna(-1);s=df['score_'+label]
            if not y.isin([-1,0,1]).all() or not s.between(0,1).all(): raise ValueError('Invalid labels or probabilities')
            curve=pd.DataFrame(threshold_curve(y,s,fp,fn));st.line_chart(curve.set_index('threshold')[['precision','recall','f1']])
            st.line_chart(curve.set_index('threshold')[['cost']]);st.dataframe(curve.iloc[[round(threshold*100)]])
        except (KeyError,ValueError) as e:st.error(str(e))
elif page=='Review & appeals':
    st.caption('Requires reviewer key. Text appears only if redacted retention was explicitly enabled; otherwise use the source system reference.')
    if st.button('Load recent decisions'):
        r=request('GET','/v1/reviews')
        if r:st.session_state['review_items']=r['items']
    items=st.session_state.get('review_items',[])
    for item in items:
        with st.expander(item['id']+' • '+item['payload']['decision']):
            st.write(item['text'] or 'Text not retained');st.json(item['payload']);st.write(item['reviews'])
            with st.form(item['id']):
                decision=st.selectbox('Decision',['ALLOW','FLAG','REVIEW','BLOCK'])
                kind=st.selectbox('Record type',['review','appeal']);reason=st.text_input('Reason (no personal information)')
                if st.form_submit_button('Record decision'):
                    r=request('POST','/v1/reviews/'+item['id'],json={'decision':decision,'reason':reason,'kind':kind})
                    if r:st.success('Audit entry recorded. Refresh to see history.')
elif page=='Analytics':
    if st.button('Refresh analytics'):
        r=request('GET','/v1/analytics')
        if r:
            st.metric('Predictions recorded',r['total']);st.bar_chart(pd.Series(r['decisions'],name='count'))
            st.line_chart(pd.Series(r['daily_utc'],name='volume'));st.caption(r['note'])
else:
    st.warning('Engineering prototype. No real pretrained moderation weights or validated Hinglish capability are bundled.')
    st.markdown('''**Implemented:** API, cascade routing, policy guards, review history, batch processing, durable CSV jobs, training and evaluation commands.

**Next:** licensed data ingestion → annotation audit → train both checkpoints → calibration → frozen-test/fairness results → load and deployment validation.

See `docs/PROJECT_JOURNAL.md` for what, why, how, verification and outstanding work.''')
