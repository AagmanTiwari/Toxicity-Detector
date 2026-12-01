"""Compare real evaluation artifacts on the SAME frozen test manifest."""
import argparse
import json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('baseline');p.add_argument('candidate');p.add_argument('--tolerance',type=float,default=.01);a=p.parse_args()
b=json.loads(Path(a.baseline).read_text());c=json.loads(Path(a.candidate).read_text())
if not b.get('test_manifest_sha256') or b['test_manifest_sha256']!=c.get('test_manifest_sha256'):
    raise SystemExit('FAIL: require identical frozen-test manifest hashes in both reports')
for label,old in b['labels'].items():
    new=c['labels'][label]
    if old['f1'] is None or new['f1'] is None:raise SystemExit('FAIL: missing observed label metrics')
    if new['f1']<old['f1']-a.tolerance:raise SystemExit('FAIL: F1 regression for '+label)
print('PASS: per-label F1 gate. Fairness, calibration and latency still require independent gates.')
