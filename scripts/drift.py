"""Score PSI is a monitoring signal, not evidence of quality degradation."""
import argparse
import json
import numpy as np
import pandas as pd
from toxicity.core import LABELS

p=argparse.ArgumentParser();p.add_argument('reference');p.add_argument('current');a=p.parse_args()
reference=pd.read_csv(a.reference);current=pd.read_csv(a.current);report={}
for label in LABELS:
    name='score_'+label
    a1=np.histogram(reference[name],bins=np.linspace(0,1,11))[0].astype(float)+.5
    b1=np.histogram(current[name],bins=np.linspace(0,1,11))[0].astype(float)+.5
    a1/=a1.sum();b1/=b1.sum()
    report[label]={'psi':float(np.sum((b1-a1)*np.log(b1/a1))), 'reference_n':len(reference),'current_n':len(current)}
print(json.dumps(report,indent=2))
