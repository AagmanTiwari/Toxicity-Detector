import argparse
import json
import hashlib
from pathlib import Path
import torch
from transformers import AutoTokenizer
from onnxruntime.quantization import quantize_dynamic, QuantType
from toxicity.model import MultiHead

p=argparse.ArgumentParser(); p.add_argument('checkpoint'); a=p.parse_args(); path=Path(a.checkpoint)
model=MultiHead.load(path); tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
x=tokenizer('An example for exporting the moderation model.',return_tensors='pt')
torch.onnx.export(model,(x['input_ids'],x['attention_mask']),str(path/'model.onnx'),opset_version=17,
                  input_names=['input_ids','attention_mask'],output_names=['class_logits','label_logits'],
                  dynamic_axes={k:{0:'batch',1:'sequence'} for k in ('input_ids','attention_mask')},dynamo=False)
quantize_dynamic(str(path/'model.onnx'),str(path/'model.int8.onnx'),weight_type=QuantType.QInt8,op_types_to_quantize=['MatMul','Gemm'])
manifest=json.loads((path/'manifest.json').read_text())
manifest['version']=manifest['version']+'-int8-'+hashlib.sha256((path/'model.int8.onnx').read_bytes()).hexdigest()[:12]
manifest['validated']=False
(path/'manifest.json').write_text(json.dumps(manifest,indent=2))
print('Exported. Re-evaluate INT8 outputs and recalibrate before approval; export is not validation.')
