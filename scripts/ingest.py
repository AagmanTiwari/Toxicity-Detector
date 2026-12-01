"""Conservative adapters for user-obtained Jigsaw and Davidson CSVs; no automatic downloads."""
import argparse
from pathlib import Path
import pandas as pd
from toxicity.core import LABELS

p=argparse.ArgumentParser();p.add_argument('--source',choices=['jigsaw','davidson'],required=True)
p.add_argument('--input',required=True);p.add_argument('--out',required=True);a=p.parse_args()
raw=pd.read_csv(a.input);out=pd.DataFrame(index=raw.index)
out['text']=raw['comment_text' if a.source=='jigsaw' else 'tweet'];out['class_label']=''
for label in LABELS:out[label]=''
if a.source=='davidson':
    mapping={0:'hate',1:'offensive',2:'neutral'}
    if not raw['class'].isin(mapping).all():raise ValueError('Unexpected Davidson classes')
    out['class_label']=raw['class'].map(mapping)
else:
    mapping={'toxic':'toxicity','insult':'insult','threat':'threat','identity_hate':'identity_attack','obscene':'obscene'}
    for old,new in mapping.items():
        if old in raw:
            if not raw[old].dropna().isin([0,1]).all():raise ValueError('Use binary Jigsaw Toxic Comment labels; soft labels need separate adjudication')
            out[new]=raw[old]
# No neutral inference from missing labels. No fabricated author IDs.
out['source']=a.source
for name in ['author_id','thread_id']:
    if name in raw:out[name]=raw[name]
path=Path(a.out);path.parent.mkdir(parents=True,exist_ok=True);out.to_csv(path,index=False)
print(f'{len(out)} canonical rows saved. Audit label mapping before training.')
