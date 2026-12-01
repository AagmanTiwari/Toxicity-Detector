import json
from fastapi.testclient import TestClient
import pytest
from api.main import create_app
from scripts.worker import run_once

@pytest.fixture
def client(tmp_path,monkeypatch):
    monkeypatch.setenv('API_KEY','a'*32);monkeypatch.setenv('REVIEWER_KEY','b'*32)
    monkeypatch.setenv('STORE_TEXT','false');monkeypatch.setenv('RATE_LIMIT','1000')
    with TestClient(create_app(str(tmp_path/'api.db'))) as c:yield c

API={'X-API-Key':'a'*32};REVIEW={'X-API-Key':'b'*32}

def test_auth(client):
    assert client.post('/v1/predict',json={'text':'hello'}).status_code==401
    assert client.get('/v1/reviews',headers=API).status_code==403

def test_prediction_and_metrics(client):
    r=client.post('/v1/predict',headers=API,json={'text':'You are stupid','language':'en'})
    assert r.status_code==200 and r.json()['decision']=='REVIEW'
    assert 'moderation_predictions_total' in client.get('/metrics',headers=API).text

@pytest.mark.parametrize('text',['','  ','x'*4001])
def test_bad_input(client,text):
    assert client.post('/v1/predict',headers=API,json={'text':text}).status_code==422

def test_batch_limit(client):
    assert client.post('/v1/predict/batch',headers=API,json={'items':[{'text':'hello'}]*101}).status_code==422

def test_review_and_appeal(client):
    ident=client.post('/v1/predict',headers=API,json={'text':'hello'}).json()['request_id']
    for kind in ['review','appeal']:
        assert client.post('/v1/reviews/'+ident,headers=REVIEW,json={'decision':'ALLOW','reason':'Context checked','kind':kind}).status_code==200
    items=client.get('/v1/reviews',headers=REVIEW).json()['items']
    assert len(items[0]['reviews'])==2 and items[0]['text'] is None
    assert client.post('/v1/reviews/missing',headers=REVIEW,json={'decision':'ALLOW','reason':'checked'}).status_code==404

def test_jobs_require_retention(client):
    assert client.post('/v1/jobs',headers=REVIEW,json={'csv_text':'text\nhello','text_column':'text'}).status_code==409

def test_durable_job(client):
    store=client.app.state.store;store.retain_text=True
    r=client.post('/v1/jobs',headers=REVIEW,json={'csv_text':'text,email\nhello,a@b.com','text_column':'text'})
    assert r.status_code==202
    ident=r.json()['job_id'];assert run_once(store,client.app.state.engine)
    result=client.get('/v1/jobs/'+ident,headers=REVIEW).json()
    assert result['status']=='done' and result['progress']==1
    assert result['rows'][0]['original']['email']=='[EMAIL]'
    assert not run_once(store,client.app.state.engine)

def test_rate_limit(client,monkeypatch):
    monkeypatch.setenv('RATE_LIMIT','1')
    assert client.get('/v1/policy',headers=API).status_code==200
    assert client.get('/v1/policy',headers=API).status_code==429

def test_bad_config(tmp_path,monkeypatch):
    monkeypatch.setenv('API_KEY','short')
    with pytest.raises(RuntimeError):create_app(str(tmp_path/'bad.db'))
