import csv
import io
import json
import os
import secrets
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import Response
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from pydantic import BaseModel, Field, field_validator
from toxicity.core import Cascade, DemoModel, Policy, redact
from toxicity.store import Store

ROOT = Path(__file__).resolve().parents[1]
REQUESTS = Counter('moderation_predictions_total', 'Predictions', ['decision', 'stage'])
LATENCY = Histogram('moderation_inference_seconds', 'End to end inference latency')
SCORES = Histogram('moderation_score', 'Distribution per label', ['label'], buckets=(.1,.2,.4,.6,.8,.9,.95,1))


def engine_from_env():
    policy = Policy.load(os.getenv('POLICY_PATH', str(ROOT / 'configs/policy.json')))
    if os.getenv('MODEL_MODE', 'demo') == 'demo':
        return Cascade(DemoModel(), None, policy)
    if os.getenv('MODEL_MODE') != 'transformer':
        raise ValueError('MODEL_MODE must be demo or transformer')
    from toxicity.model import TransformerBackend
    fast = TransformerBackend(os.environ['STAGE1_PATH'])
    slow = TransformerBackend(os.environ['STAGE2_PATH']) if os.getenv('STAGE2_PATH') else None
    calibration = json.loads(Path(os.environ['CALIBRATION_PATH']).read_text()) if os.getenv('CALIBRATION_PATH') else {}
    return Cascade(fast, slow, policy, calibration)


class TextInput(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    language: Literal['en', 'hi', 'hinglish', 'other'] | None = None

    @field_validator('text')
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError('Text must not be blank')
        return value


class BatchInput(BaseModel):
    items: list[TextInput] = Field(min_length=1, max_length=100)


class ReviewInput(BaseModel):
    decision: Literal['ALLOW', 'FLAG', 'REVIEW', 'BLOCK']
    reason: str = Field(min_length=3, max_length=1000)
    kind: Literal['review', 'appeal'] = 'review'


class JobInput(BaseModel):
    csv_text: str = Field(min_length=1, max_length=1000000)
    text_column: str = Field(min_length=1, max_length=100)
    language: Literal['en', 'hi', 'hinglish', 'other'] | None = None


def create_app(db_path=None, engine=None):
    api_key = os.getenv('API_KEY', '')
    reviewer_key = os.getenv('REVIEWER_KEY', '')
    if len(api_key) < 24 or len(reviewer_key) < 24 or api_key == reviewer_key:
        raise RuntimeError('Set distinct API_KEY and REVIEWER_KEY, each at least 24 characters')
    path = db_path or os.getenv('DB_PATH', str(ROOT / 'runtime/moderation.sqlite'))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    store = Store(path, os.getenv('STORE_TEXT', 'false').lower() == 'true', int(os.getenv('RETENTION_DAYS', '7')))
    engine = engine or engine_from_env()
    store.purge()
    lock = threading.Lock()
    inference_lock = threading.Lock()
    windows = defaultdict(deque)

    @asynccontextmanager
    async def lifespan(app):
        yield

    app = FastAPI(title='Guardrail • Moderation Workbench', version='0.1.0', lifespan=lifespan)
    app.state.store, app.state.engine = store, engine

    def auth(x_api_key: str = Header(default='')):
        if secrets.compare_digest(x_api_key, reviewer_key):
            role = 'reviewer'
        elif secrets.compare_digest(x_api_key, api_key):
            role = 'predictor'
        else:
            raise HTTPException(401, 'Invalid API key')
        with lock:
            now = time.monotonic()
            queue = windows[role]
            while queue and queue[0] < now - 60:
                queue.popleft()
            if len(queue) >= int(os.getenv('RATE_LIMIT', '120')):
                raise HTTPException(429, 'Rate limit exceeded', headers={'Retry-After': '60'})
            queue.append(now)
        return role

    def reviewer(role=Depends(auth)):
        if role != 'reviewer':
            raise HTTPException(403, 'Reviewer key required')
        return role

    def predict(item):
        try:
            with LATENCY.time(), inference_lock:
                result = engine.run(item.text, item.language)
        except Exception:
            # Never include submitted text or model internals in an HTTP error.
            raise HTTPException(503, 'Inference unavailable; no moderation decision produced') from None
        result['request_id'] = store.save(result, item.text)
        REQUESTS.labels(result['decision'], str(result['stage'])).inc()
        for label, score in result['scores'].items():
            SCORES.labels(label).observe(score)
        return result

    @app.get('/health')
    def health():
        return {'status': 'ok', 'model': engine.fast.version, 'validated': engine.fast.validated}

    @app.get('/metrics', dependencies=[Depends(auth)])
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post('/v1/predict', dependencies=[Depends(auth)])
    def single(item: TextInput):
        return predict(item)

    @app.post('/v1/predict/batch', dependencies=[Depends(auth)])
    def batch(data: BatchInput):
        return {'results': [predict(item) for item in data.items]}

    @app.post('/v1/explain', dependencies=[Depends(auth)])
    def explain(item: TextInput):
        result = predict(item)
        result['explanation_note'] = 'Demo highlights are rule matches. For transformer attribution run scripts/explain.py locally; scores do not prove intent.'
        return result

    @app.get('/v1/reviews', dependencies=[Depends(reviewer)])
    def reviews():
        return {'items': store.queue()}

    @app.post('/v1/reviews/{ident}', dependencies=[Depends(reviewer)])
    def add_review(ident: str, data: ReviewInput):
        try:
            return {'id': store.review(ident, 'reviewer-key', data.decision, data.reason, data.kind)}
        except KeyError:
            raise HTTPException(404, 'Unknown prediction') from None

    @app.get('/v1/analytics', dependencies=[Depends(reviewer)])
    def analytics():
        with store.db() as db:
            rows = db.execute('SELECT created,payload FROM predictions').fetchall()
        counts, daily = defaultdict(int), defaultdict(int)
        for row in rows:
            counts[json.loads(row['payload'])['decision']] += 1
            daily[time.strftime('%Y-%m-%d', time.gmtime(row['created']))] += 1
        return {'total': len(rows), 'decisions': dict(counts), 'daily_utc': dict(daily),
                'note': 'Decision counts are workflow statistics, not measured toxicity prevalence.'}

    @app.get('/v1/policy', dependencies=[Depends(auth)])
    def get_policy():
        return {'config': engine.policy.config, 'digest': engine.policy.digest}

    @app.post('/v1/jobs', dependencies=[Depends(reviewer)], status_code=202)
    def new_job(data: JobInput):
        if not store.retain_text:
            raise HTTPException(409, 'Durable CSV jobs require STORE_TEXT=true; uploads are redacted and retained until purge')
        try:
            reader = csv.DictReader(io.StringIO(data.csv_text))
            if not reader.fieldnames or data.text_column not in reader.fieldnames:
                raise ValueError('Text column missing')
            if len(reader.fieldnames) != len(set(reader.fieldnames)):
                raise ValueError('Duplicate column names')
            rows = []
            for row in reader:
                if len(rows) >= 1000 or None in row or any(v is None for v in row.values()):
                    raise ValueError('Max 1000 well-formed rows')
                TextInput(text=row[data.text_column], language=data.language)
                rows.append({k: redact(v) for k, v in row.items()})
            if not rows:
                raise ValueError('CSV is empty')
        except (ValueError, csv.Error):
            raise HTTPException(422, 'Invalid CSV: require a text column, 1–1000 rows and 1–4000 characters per text') from None
        ident = str(uuid.uuid4())
        payload = {'rows': rows, 'column': data.text_column, 'language': data.language}
        with store.db() as db:
            db.execute('INSERT INTO jobs VALUES(?,?,?,?,?,?,?)', (ident,time.time(),'queued',0,len(rows),json.dumps(payload),None))
        return {'job_id': ident, 'status': 'queued'}

    @app.get('/v1/jobs/{ident}', dependencies=[Depends(reviewer)])
    def job_status(ident: str):
        with store.db() as db:
            row = db.execute('SELECT * FROM jobs WHERE id=?', (ident,)).fetchone()
        if not row:
            raise HTTPException(404, 'Unknown job')
        item = dict(row)
        result = json.loads(item.pop('result'))
        if item['status'] == 'done':
            item['rows'] = result['rows']
        return item

    @app.post('/v1/admin/purge', dependencies=[Depends(reviewer)])
    def purge():
        store.purge()
        return {'status': 'retention_applied'}

    return app
