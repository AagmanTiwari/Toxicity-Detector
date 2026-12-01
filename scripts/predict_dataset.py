"""Produce logits for calibration or scores for evaluation from an actual checkpoint."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from toxicity.core import Cascade, LABELS, CLASSES, Policy, normalize
from toxicity.model import TransformerBackend

p=argparse.ArgumentParser(); p.add_argument('--model',required=True); p.add_argument('--data',required=True)
p.add_argument('--out',required=True); p.add_argument('--calibration'); a=p.parse_args()
model=TransformerBackend(a.model); frame=pd.read_csv(a.data)
cal=json.loads(Path(a.calibration).read_text()) if a.calibration else {}
engine=Cascade(model,None,Policy.load('configs/policy.json'),cal)
c_logits=[]; m_logits=[]
for text in frame.text:
    pred=model.predict(normalize(text)); c_logits.append(pred.class_logits); m_logits.append(pred.label_logits)
probs=[engine.probabilities(type('P',(),{'class_logits':c,'label_logits':m})(),model) for c,m in zip(c_logits,m_logits)]
out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
for label in LABELS: frame['score_'+label]=[x[1][label] for x in probs]
for i, name in enumerate(CLASSES): frame['class_score_'+name]=[x[0][i] for x in probs]
frame['predicted_class']=[CLASSES[int(np.argmax(x[0]))] for x in probs]
frame.to_csv(out.with_suffix('.csv'),index=False)
y=frame[list(LABELS)].fillna(-1).to_numpy(float)
yc=np.array([CLASSES.index(x) if x in CLASSES else -1 for x in frame.class_label.fillna('')])
np.savez(out.with_suffix('.npz'),class_logits=c_logits,label_logits=m_logits,y_class=yc,y_labels=y,model_version=model.version)
