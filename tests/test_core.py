import json
import tempfile
from pathlib import Path
import pytest
from toxicity.core import Cascade, DemoModel, LABELS, Policy, Prediction, normalize, redact
from toxicity.store import Store

ROOT=Path(__file__).resolve().parents[1]

def policy(auto=False):
    config=json.loads((ROOT/'configs/policy.json').read_text());config['auto_actions']=auto
    return Policy(config)

class Fixed:
    version='fixed';validated=True
    def __init__(self,c=None,m=None,truncated=False):
        self.c=c or [-8,-8,8];self.m=m or [-8]*6;self.truncated=truncated;self.calls=0
    def predict(self,text):
        self.calls+=1;return Prediction(self.c,self.m,[],self.truncated)

def engine(fast=None,slow=None):
    return Cascade(fast or Fixed(),slow,policy(True),{'fixed':{'class_temperature':1,'label_temperatures':[1]*6}})

@pytest.mark.parametrize('text',['hello','You are stupid','I am gay','I am Muslim','not stupid','"kill" was quoted','i d i o t','h@te','tum pagal ho','😀'])
def test_demo_cannot_auto_act(text):
    r=Cascade(DemoModel(),None,policy(True)).run(text,'en')
    assert r['decision']=='REVIEW' and not r['calibrated']

def test_safe_exit():
    slow=Fixed();r=engine(slow=slow).run('hello','en')
    assert r['decision']=='ALLOW' and slow.calls==0

def test_uncertain_routes_slow():
    fast=Fixed(m=[0]*6);slow=Fixed()
    assert engine(fast,slow).run('hello','en')['stage']==2
    assert slow.calls==1

def test_missing_stage2_abstains():
    assert engine(Fixed(m=[0]*6)).run('hello','en')['decision']=='REVIEW'

def test_unsupported_language_abstains():
    assert engine().run('hello','hinglish')['decision']=='REVIEW'

def test_unknown_language_abstains():
    assert engine().run('bonjour')['decision']=='REVIEW'

def test_truncation_abstains():
    assert engine(Fixed(truncated=True)).run('hello','en')['decision']=='REVIEW'

def test_unvalidated_abstains():
    fast=Fixed();fast.validated=False
    assert engine(fast).run('hello','en')['decision']=='REVIEW'

def test_uncalibrated_abstains():
    assert Cascade(Fixed(),None,policy(True)).run('hello','en')['decision']=='REVIEW'

def test_threat_block():
    assert engine(Fixed(m=[-8,-8,8,-8,-8,-8])).run('threat','en')['decision']=='BLOCK'

def test_obscene_flag():
    assert engine(Fixed(m=[-8,-8,-8,-8,8,-8])).run('obscene','en')['decision']=='FLAG'

def test_nan_fails():
    with pytest.raises(ValueError):engine(Fixed(m=[float('nan')]*6)).run('text','en')

def test_normalization_preserves_negation_and_emoji():
    assert normalize('not\u200b stupid  😀')=='not stupid 😀'

def test_redaction():
    text=redact('Email a@b.com or +91 98765 43210 @username')
    assert 'a@b.com' not in text and '98765' not in text and '@username' not in text

def test_policy_rejects_invalid_threshold():
    config=policy().config;config['labels']['threat']={'low':.9,'high':.1}
    with pytest.raises(ValueError):Policy(config)

def test_default_persistence_has_no_text_or_tokens(tmp_path):
    store=Store(str(tmp_path/'db'))
    r=Cascade(DemoModel(),None,policy()).run('You are stupid at a@b.com','en')
    store.save(r,'You are stupid at a@b.com')
    row=store.queue()[0]
    assert row['text'] is None and 'evidence' not in row['payload'] and 'evidence_text' not in row['payload']

def test_reviews_append_and_purge(tmp_path):
    store=Store(str(tmp_path/'db'));ident=store.save({'decision':'REVIEW'},'text')
    store.review(ident,'moderator','ALLOW','context');store.review(ident,'moderator','BLOCK','appealed','appeal')
    assert len(store.queue()[0]['reviews'])==2
    store.retention_days=-1;store.purge();assert not store.queue()

def test_offensive_class_disagreement_abstains():
    r=engine(Fixed(c=[-8,8,-8]),Fixed(c=[-8,8,-8])).run('text','en')
    assert r['decision']=='REVIEW' and 'head_disagreement' in r['reason_codes']
