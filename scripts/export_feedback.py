"""Export adjudication candidates, never silently turn policy overrides into taxonomy labels."""
import argparse
import json
from pathlib import Path
from toxicity.store import Store
p=argparse.ArgumentParser();p.add_argument('--db',default='runtime/moderation.sqlite');p.add_argument('--out',required=True);a=p.parse_args()
store=Store(a.db)
with store.db() as db:
    rows=db.execute('SELECT p.id,p.text,p.payload,r.decision,r.reason,r.kind,r.created FROM predictions p JOIN reviews r ON p.id=r.prediction_id ORDER BY r.created').fetchall()
path=Path(a.out);path.parent.mkdir(parents=True,exist_ok=True)
with path.open('w') as f:
    for row in rows:
        item=dict(row);item['requires_taxonomy_annotation']=True
        f.write(json.dumps(item)+'\n')
print('Exported review candidates. Require consent, deduplication, label adjudication and holdout isolation before retraining.')
