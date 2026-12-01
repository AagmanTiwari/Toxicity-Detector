import argparse
import json
import hashlib
from pathlib import Path
import pandas as pd
from toxicity.core import LABELS, CLASSES
from sklearn.metrics import classification_report, confusion_matrix
from toxicity.evaluation import binary_metrics, fairness, reliability


def main():
    p=argparse.ArgumentParser(); p.add_argument('predictions'); p.add_argument('--out',default='reports/evaluation.json'); p.add_argument('--group-column'); p.add_argument('--test-manifest'); a=p.parse_args()
    df=pd.read_csv(a.predictions); report={'labels':{},'fairness':{}}
    if a.test_manifest: report['test_manifest_sha256']=hashlib.sha256(Path(a.test_manifest).read_bytes()).hexdigest()
    if 'predicted_class' in df and 'class_label' in df:
        known=df[df.class_label.isin(CLASSES)]
        if len(known):
            report['class_report']=classification_report(known.class_label,known.predicted_class,labels=list(CLASSES),output_dict=True,zero_division=0)
            report['class_confusion_matrix']=confusion_matrix(known.class_label,known.predicted_class,labels=list(CLASSES)).tolist()
            report['class_order']=list(CLASSES)
    for label in LABELS:
        y=df[label].fillna(-1).to_numpy(); s=df['score_'+label].to_numpy()
        report['labels'][label]={**binary_metrics(y,s),**reliability(y,s)}
        if a.group_column:
            group=df[a.group_column].fillna(0).astype(float)>=.5
            report['fairness'][label]=fairness(y,s,group)
    available=[x['f1'] for x in report['labels'].values() if x['f1'] is not None]
    report['macro_f1_observed_labels']=sum(available)/len(available) if available else None
    path=Path(a.out); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report,indent=2))
if __name__=='__main__': main()
