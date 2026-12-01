import numpy as np
import pandas as pd
import pytest
from toxicity.evaluation import binary_metrics,fairness,reliability,threshold_curve
from scripts.split_data import split
from scripts.calibrate import fit

def test_missing_labels_ignored():
    assert binary_metrics([1,0,-1],[.9,.1,.99])['f1']==1

def test_degenerate_groups_report_null():
    r=fairness([1,1],[.9,.8],[True,True]);assert r['fpr'] is None and r['subgroup_auc'] is None

def test_bias_cross_groups():
    r=fairness([0,1,0,1],[.1,.9,.2,.8],[True,True,False,False])
    assert r['bpsn_auc']==1 and r['bnsp_auc']==1 and r['fpr']==0

def test_reliability_endpoint():
    assert reliability([0,1],[0,1])['ece']==0

def test_threshold_cost():
    rows=threshold_curve([0,1],[.2,.8]);assert rows[50]['cost']==0

def test_group_disjoint_splits():
    df=pd.DataFrame({'text':['post '+str(i) for i in range(100)],'author':[i//2 for i in range(100)],'class_label':'neutral'})
    pieces=split(df,'author');groups=[set(x.author) for x in pieces.values()]
    for i,g in enumerate(groups):
        for h in groups[i+1:]:assert not g & h
    assert sum(len(x) for x in pieces.values())==100

def test_conflicting_duplicates_rejected():
    df=pd.DataFrame({'text':['hello','hello'],'class_label':['hate','neutral']})
    with pytest.raises(ValueError):split(df)

def test_calibration_rejects_sparse_data():
    with pytest.raises(ValueError):fit(np.array([1,2]),np.array([0,1]))

def test_temperature_positive():
    assert fit(np.array([-3,3]*20),np.array([0,1]*20))>0
