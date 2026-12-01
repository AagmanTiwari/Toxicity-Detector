"""Local Integrated Gradients for one label. Does not send text to any external service."""
import argparse
import json
import torch
from captum.attr import LayerIntegratedGradients
from transformers import AutoTokenizer
from toxicity.core import LABELS, normalize
from toxicity.model import MultiHead

p=argparse.ArgumentParser(); p.add_argument('checkpoint'); p.add_argument('--text',required=True)
p.add_argument('--label',choices=LABELS,default='toxicity'); a=p.parse_args()
model=MultiHead.load(a.checkpoint); tokenizer=AutoTokenizer.from_pretrained(a.checkpoint,local_files_only=True)
x=tokenizer(normalize(a.text),return_tensors='pt',truncation=True,max_length=256)
ids,mask=x['input_ids'],x['attention_mask']; baseline=ids.clone()
special=set(tokenizer.all_special_ids)
for i,token in enumerate(ids[0]):
    if int(token) not in special: baseline[0,i]=tokenizer.pad_token_id

def forward(input_ids,attention_mask): return model(input_ids,attention_mask)[1][:,LABELS.index(a.label)]
ig=LayerIntegratedGradients(forward,model.encoder.get_input_embeddings())
attrs,delta=ig.attribute(ids,baselines=baseline,additional_forward_args=(mask,),n_steps=50,return_convergence_delta=True)
values=attrs.sum(-1)[0].detach().tolist()
print(json.dumps({'method':'layer_integrated_gradients','target':a.label,
                  'tokens':tokenizer.convert_ids_to_tokens(ids[0]),'attributions':values,
                  'convergence_delta':delta.tolist(),'note':'Attribution is not evidence of intent.'},indent=2))
