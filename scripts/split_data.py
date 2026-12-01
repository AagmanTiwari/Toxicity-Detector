"""Canonical CSV -> train/calibration/tuning/test, grouped by author/thread or normalized text."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from toxicity.core import normalize


def split(df, group_column=None):
    df = df.copy()
    df['_hash'] = df.text.map(lambda t: hashlib.sha256(normalize(str(t)).lower().encode()).hexdigest())
    # Conflicting duplicate annotations need manual adjudication, never arbitrary first-row selection.
    compare = [x for x in ['class_label','toxicity','insult','threat','identity_attack','obscene','sexual_explicit'] if x in df]
    for _, rows in df.groupby('_hash'):
        if len(rows[compare].fillna('').drop_duplicates()) > 1:
            raise ValueError('Conflicting duplicate text annotations; adjudicate before splitting')
    df = df.drop_duplicates('_hash').reset_index(drop=True)
    if group_column and df[group_column].isna().any():
        raise ValueError('Group column contains missing identifiers')
    groups = df[group_column].astype(str) if group_column else df['_hash']
    remaining = df.index.to_numpy()
    result = {}
    for name, fraction in [('test',.15),('tuning',.15/.85),('calibration',.15/.70)]:
        splitter = GroupShuffleSplit(n_splits=1,test_size=fraction,random_state=42)
        train_idx, held_idx = next(splitter.split(remaining,groups=groups.iloc[remaining]))
        result[name] = df.iloc[remaining[held_idx]].drop(columns='_hash')
        remaining = remaining[train_idx]
    result['train'] = df.iloc[remaining].drop(columns='_hash')
    return result


def main():
    p=argparse.ArgumentParser(); p.add_argument('csv'); p.add_argument('--group-column'); p.add_argument('--out',default='data/private/splits')
    a=p.parse_args(); destination=Path(a.out)
    if destination.exists() and any(destination.iterdir()):
        raise ValueError('Refusing to overwrite frozen splits; choose a new version directory')
    pieces=split(pd.read_csv(a.csv),a.group_column); destination.mkdir(parents=True,exist_ok=True)
    manifest={}
    for name,frame in pieces.items():
        path=destination/(name+'.csv'); frame.to_csv(path,index=False)
        manifest[name]={'rows':len(frame),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    (destination/'manifest.json').write_text(json.dumps(manifest,indent=2))

if __name__=='__main__': main()
