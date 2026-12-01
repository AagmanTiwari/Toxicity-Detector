import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score


def binary_metrics(y, scores, threshold=.5):
    y,scores=np.asarray(y),np.asarray(scores)
    mask=y>=0; y,scores=y[mask],scores[mask]
    if not len(y): return {'n':0,'precision':None,'recall':None,'f1':None,'pr_auc':None}
    pred=scores>=threshold
    return {'n':len(y),'precision':float(precision_score(y,pred,zero_division=0)),
            'recall':float(recall_score(y,pred,zero_division=0)),
            'f1':float(f1_score(y,pred,zero_division=0)),
            'pr_auc':float(average_precision_score(y,scores)) if len(set(y))==2 else None}


def reliability(y,scores,bins=10):
    y,scores=np.asarray(y),np.asarray(scores)
    mask=y>=0; y,scores=y[mask],scores[mask]
    rows=[]; ece=0.
    for i in range(bins):
        selected=(scores>=i/bins)&((scores<(i+1)/bins) if i<bins-1 else (scores<=1))
        n=int(selected.sum())
        if n:
            confidence=float(scores[selected].mean()); observed=float(y[selected].mean())
            ece+=n/max(1,len(y))*abs(confidence-observed)
            rows.append({'lower':i/bins,'upper':(i+1)/bins,'n':n,'confidence':confidence,'observed':observed})
    return {'ece':ece if len(y) else None,'bins':rows}


def fairness(y,scores,group,threshold=.5):
    y,scores,group=np.asarray(y),np.asarray(scores),np.asarray(group,dtype=bool)
    valid=y>=0; y,scores,group=y[valid],scores[valid],group[valid]
    def auc(mask):
        return float(roc_auc_score(y[mask],scores[mask])) if len(set(y[mask]))==2 else None
    negatives=group&(y==0)
    return {'n':int(group.sum()),'negative_n':int(negatives.sum()),
            'fpr':float((scores[negatives]>=threshold).mean()) if negatives.any() else None,
            'subgroup_auc':auc(group), 'bpsn_auc':auc((group&(y==0))|(~group&(y==1))),
            'bnsp_auc':auc((group&(y==1))|(~group&(y==0)))}


def threshold_curve(y,scores,fp_cost=1,fn_cost=5):
    y,scores=np.asarray(y),np.asarray(scores); valid=y>=0; y,scores=y[valid],scores[valid]
    rows=[]
    for threshold in np.linspace(0,1,101):
        pred=scores>=threshold
        rows.append({'threshold':float(threshold),**binary_metrics(y,scores,threshold),
                     'cost':int(((pred)&(y==0)).sum())*fp_cost+int(((~pred)&(y==1)).sum())*fn_cost})
    return rows
