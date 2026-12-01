"""One durable SQLite worker. Interrupted jobs retry from start; outputs replace atomically."""
import json
import os
import time
from pathlib import Path
from api.main import engine_from_env
from toxicity.store import Store


def run_once(store, engine):
    with store.db() as db:
        db.execute('BEGIN IMMEDIATE')
        row = db.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY created LIMIT 1").fetchone()
        if not row:
            return False
        db.execute("UPDATE jobs SET status='running' WHERE id=?", (row['id'],))
    try:
        payload = json.loads(row['result'])
        output = []
        for i, original in enumerate(payload['rows']):
            result = engine.run(original[payload['column']], payload['language'])
            output.append({'original': original, 'moderation': {k:v for k,v in result.items() if k not in ('evidence_text','evidence')}})
            with store.db() as db:
                db.execute('UPDATE jobs SET progress=? WHERE id=?', (i+1, row['id']))
        with store.db() as db:
            db.execute("UPDATE jobs SET status='done',result=? WHERE id=?", (json.dumps({'rows':output}),row['id']))
    except Exception:
        with store.db() as db:
            db.execute("UPDATE jobs SET status='failed',error='Processing failed' WHERE id=?", (row['id'],))
    return True


def main():
    path = os.getenv('DB_PATH', 'runtime/moderation.sqlite')
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    store = Store(path, True, int(os.getenv('RETENTION_DAYS','7')))
    engine = engine_from_env()
    # Exactly one worker is supported. Start only after stopping the previous worker.
    with store.db() as db:
        db.execute("UPDATE jobs SET status='queued',progress=0 WHERE status='running'")
    while True:
        store.purge()
        if not run_once(store, engine):
            time.sleep(2)

if __name__ == '__main__':
    main()
