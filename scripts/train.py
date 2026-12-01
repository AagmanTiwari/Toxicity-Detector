"""Train canonical CSV with class_label + six labels. Blank cells remain unknown."""
import argparse
import hashlib
import json
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer
from toxicity.core import CLASSES, LABELS, normalize
from toxicity.model import MultiHead, masked_loss


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train', required=True)
    p.add_argument('--encoder', default='distilbert/distilbert-base-uncased')
    p.add_argument('--out', default='models/stage1')
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--mlflow', action='store_true')
    args = p.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    df = pd.read_csv(args.train).fillna('')
    for col in ['text','class_label',*LABELS]:
        if col not in df:
            raise ValueError('Missing column: '+col)
    if not len(df) or any(not str(t).strip() for t in df.text):
        raise ValueError('Require nonempty training examples')
    if any(x and x not in CLASSES for x in df.class_label):
        raise ValueError('class_label must be hate/offensive/neutral or blank')
    values = df[list(LABELS)].replace('', -1).astype(float).to_numpy()
    if not np.isin(values, [-1,0,1]).all():
        raise ValueError('Binary labels must be 0,1 or blank')
    tokenizer = AutoTokenizer.from_pretrained(args.encoder)
    model = MultiHead(AutoModel.from_pretrained(args.encoder))
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    targets = torch.tensor(values, dtype=torch.float32, device=device)
    pos = (targets==1).sum(0); neg = (targets==0).sum(0)
    weights = (neg / pos.clamp(min=1)).clamp(min=1,max=20)
    if args.mlflow:
        import mlflow
        mlflow.start_run(); mlflow.log_params(vars(args))
    for epoch in range(args.epochs):
        indices = np.random.permutation(len(df))
        losses = []
        for start in range(0,len(df),args.batch_size):
            idx = indices[start:start+args.batch_size]
            batch = tokenizer([normalize(t) for t in df.iloc[idx].text], padding=True,
                              truncation=True,max_length=256,return_tensors='pt').to(device)
            c, m = model(batch['input_ids'],batch['attention_mask'])
            y = torch.tensor([CLASSES.index(x) if x else -1 for x in df.iloc[idx].class_label],device=device)
            loss = masked_loss(c,m,y,targets[idx],weights)
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1)
            optimizer.step(); losses.append(loss.item())
        value = float(np.mean(losses))
        print(json.dumps({'epoch':epoch+1,'loss':value}))
        if args.mlflow:
            mlflow.log_metric('train_loss',value,step=epoch+1)
    digest = hashlib.sha256(Path(args.train).read_bytes()).hexdigest()
    manifest = {'version':Path(args.out).name+'-'+digest[:8]+'-'+str(args.seed), 'validated':False,
                'encoder':args.encoder,'max_length':256,'train_sha256':digest,'seed':args.seed,
                'labels':list(LABELS),'classes':list(CLASSES),'device':device}
    model.cpu().save(args.out,tokenizer,manifest)
    if args.mlflow:
        mlflow.log_artifacts(args.out); mlflow.end_run()

if __name__ == '__main__':
    main()
