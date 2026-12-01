"""SQLite prototype persistence. Text is opt-in; audit metadata always stored."""
import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from .core import redact


class Store:
    def __init__(self, path, retain_text=False, retention_days=7):
        self.path, self.retain_text, self.retention_days = path, retain_text, retention_days
        with self.db() as db:
            db.executescript('''
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS predictions(id TEXT PRIMARY KEY, created REAL, payload TEXT, text TEXT);
            CREATE TABLE IF NOT EXISTS reviews(id TEXT PRIMARY KEY, prediction_id TEXT, created REAL,
              actor TEXT, decision TEXT, reason TEXT, kind TEXT);
            CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, created REAL, status TEXT,
              progress INTEGER, total INTEGER, result TEXT, error TEXT);
            ''')

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def save(self, result, text):
        ident = str(uuid.uuid4())
        private = {k: v for k, v in result.items() if k not in ('evidence', 'evidence_text')}
        with self.db() as db:
            db.execute('INSERT INTO predictions VALUES(?,?,?,?)',
                       (ident, time.time(), json.dumps(private), redact(text) if self.retain_text else None))
        return ident

    def queue(self, limit=100):
        with self.db() as db:
            rows = db.execute('SELECT * FROM predictions ORDER BY created DESC LIMIT ?', (limit,)).fetchall()
            output = []
            for row in rows:
                item = dict(row)
                item['payload'] = json.loads(item['payload'])
                item['reviews'] = [dict(x) for x in db.execute(
                    'SELECT * FROM reviews WHERE prediction_id=? ORDER BY created', (row['id'],))]
                output.append(item)
            return output

    def review(self, ident, actor, decision, reason, kind='review'):
        with self.db() as db:
            if not db.execute('SELECT 1 FROM predictions WHERE id=?', (ident,)).fetchone():
                raise KeyError(ident)
            review_id = str(uuid.uuid4())
            db.execute('INSERT INTO reviews VALUES(?,?,?,?,?,?,?)',
                       (review_id, ident, time.time(), actor, decision, redact(reason), kind))
        return review_id

    def purge(self):
        cutoff = time.time() - self.retention_days * 86400
        with self.db() as db:
            db.execute('DELETE FROM reviews WHERE prediction_id IN (SELECT id FROM predictions WHERE created<?)', (cutoff,))
            db.execute('DELETE FROM predictions WHERE created<?', (cutoff,))
            db.execute('DELETE FROM jobs WHERE created<?', (cutoff,))
