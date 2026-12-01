"""Fit scalar class temperature and per-label temperatures on CALIBRATION split only."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp


def fit(z,y,multiclass=False):
    valid=y>=0; z,y=z[valid],y[valid]
    if len(y)<20 or len(np.unique(y))<2:
        raise ValueError('Need at least 20 observed calibration examples and two classes per head')
    def loss(log_t):
        values=z/np.exp(log_t)
        return float(np.mean(logsumexp(values,axis=1)-values[np.arange(len(y)),y.astype(int)])) if multiclass else float(np.mean(np.logaddexp(0,values)-y*values))
    return float(np.exp(minimize_scalar(loss,bounds=(-3,3),method='bounded').x))


def main():
    p=argparse.ArgumentParser(); p.add_argument('logits'); p.add_argument('--out',default='models/calibration.json'); a=p.parse_args()
    data=np.load(a.logits,allow_pickle=False)
    entry={'class_temperature':fit(data['class_logits'],data['y_class'],True),
           'label_temperatures':[fit(data['label_logits'][:,i],data['y_labels'][:,i]) for i in range(6)]}
    path=Path(a.out); result=json.loads(path.read_text()) if path.exists() else {}
    result[str(data['model_version'])]=entry; path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2))
if __name__=='__main__': main()
