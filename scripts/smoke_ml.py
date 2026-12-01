"""Offline integration check with RANDOM tiny BERT; never a moderation-quality benchmark."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import pandas as pd
from transformers import BertConfig, BertModel, BertTokenizerFast
from toxicity.core import LABELS
from toxicity.model import TransformerBackend


def main():
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp);source=root/'encoder';source.mkdir()
        (source/'vocab.txt').write_text('[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\nfriend\nstupid\nthis\nis\na\npost\n')
        tokenizer=BertTokenizerFast(vocab_file=str(source/'vocab.txt'));tokenizer.save_pretrained(source)
        BertModel(BertConfig(vocab_size=12,hidden_size=16,num_hidden_layers=1,num_attention_heads=2,intermediate_size=32)).save_pretrained(source)
        rows=[]
        for i in range(24):
            row={'text':'hello friend' if i%2 else 'this is stupid','class_label':'neutral' if i%2 else 'offensive'}
            row.update({label:i%2 for label in LABELS});rows.append(row)
        frame=pd.DataFrame(rows);data=root/'train.csv';frame.to_csv(data,index=False)
        checkpoint=root/'checkpoint'
        def run(*args):
            result=subprocess.run([sys.executable,*args],capture_output=True,text=True,env={**os.environ,'OMP_NUM_THREADS':'1','TOKENIZERS_PARALLELISM':'false'})
            if result.returncode:raise RuntimeError(result.stderr[-5000:])
            return result.stdout
        run('-m','scripts.train','--train',str(data),'--encoder',str(source),'--out',str(checkpoint),'--epochs','1')
        before=TransformerBackend(checkpoint).predict('hello friend')
        run('-m','scripts.predict_dataset','--model',str(checkpoint),'--data',str(data),'--out',str(root/'preds'))
        run('-m','scripts.calibrate',str(root/'preds.npz'),'--out',str(root/'calibration.json'))
        run('-m','scripts.evaluate',str(root/'preds.csv'),'--out',str(root/'evaluation.json'))
        explain=json.loads(run('-m','scripts.explain',str(checkpoint),'--text','hello friend'))
        run('-m','scripts.export_onnx',str(checkpoint))
        after=TransformerBackend(checkpoint).predict('hello friend')
        error=max(abs(x-y) for x,y in zip(before.label_logits,after.label_logits))
        if error>.1:raise AssertionError('Tiny-model quantization error unexpectedly large')
        report={'purpose':'random tiny model plumbing validation, NOT real moderation evaluation',
                'training_save_reload':True,'dataset_inference':True,'temperature_fit':True,'evaluation':True,
                'captum_attribution':len(explain['tokens'])==len(explain['attributions']),
                'onnx_int8_reload':True,'tiny_model_max_label_logit_difference':error}
        Path('reports/ml_smoke.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
