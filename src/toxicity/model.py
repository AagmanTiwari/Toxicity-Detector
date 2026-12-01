"""Optional transformer dependencies are imported only in ML mode."""
import json
import hashlib
from pathlib import Path
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer
from safetensors.torch import load_file, save_file
from .core import Prediction


class MultiHead(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        hidden = encoder.config.hidden_size
        self.dropout = nn.Dropout(.1)
        self.class_head = nn.Linear(hidden, 3)
        self.label_head = nn.Linear(hidden, 6)

    def forward(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        # Masked mean pooling works across DistilBERT, RoBERTa and XLM-R.
        mask = attention_mask.unsqueeze(-1)
        pooled = self.dropout((hidden * mask).sum(1) / mask.sum(1).clamp(min=1))
        return self.class_head(pooled), self.label_head(pooled)

    def save(self, path, tokenizer, manifest):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.encoder.config.save_pretrained(path / 'encoder')
        tokenizer.save_pretrained(path)
        save_file({k:v.contiguous().cpu() for k,v in self.state_dict().items()}, str(path/'model.safetensors'))
        manifest['version'] = manifest['version'] + '-' + hashlib.sha256((path/'model.safetensors').read_bytes()).hexdigest()[:12]
        (path/'manifest.json').write_text(json.dumps(manifest, indent=2))

    @classmethod
    def load(cls, path):
        path = Path(path)
        model = cls(AutoModel.from_config(AutoConfig.from_pretrained(path/'encoder', local_files_only=True)))
        model.load_state_dict(load_file(str(path/'model.safetensors')))
        return model.eval()


def masked_loss(class_logits, label_logits, class_targets, label_targets, pos_weight=None):
    """Unknown labels use -1 and contribute no loss. No unknown-to-negative coercion."""
    valid_class = class_targets >= 0
    class_loss = nn.functional.cross_entropy(class_logits[valid_class], class_targets[valid_class]) if valid_class.any() else class_logits.sum()*0
    mask = label_targets >= 0
    raw = nn.functional.binary_cross_entropy_with_logits(label_logits, label_targets.clamp(min=0),
                                                         reduction='none', pos_weight=pos_weight)
    label_loss = (raw * mask).sum() / mask.sum().clamp(min=1)
    return class_loss + label_loss


class TransformerBackend:
    def __init__(self, path):
        self.path = Path(path)
        self.manifest = json.loads((self.path/'manifest.json').read_text())
        self.version = self.manifest['version']
        self.validated = self.manifest.get('validated', False)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.max_length = self.manifest.get('max_length', 256)
        onnx_path = self.path/'model.int8.onnx'
        self.session = None
        if onnx_path.exists():
            import onnxruntime as ort
            self.session = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
        else:
            self.model = MultiHead.load(path)

    def predict(self, text):
        full = self.tokenizer(text, truncation=False, add_special_tokens=True)['input_ids']
        inputs = self.tokenizer(text, truncation=True, max_length=self.max_length, return_tensors='pt')
        if self.session:
            outputs = self.session.run(None, {k:inputs[k].numpy() for k in ('input_ids','attention_mask')})
            c, m = outputs[0][0].tolist(), outputs[1][0].tolist()
        else:
            with torch.inference_mode():
                c, m = self.model(inputs['input_ids'], inputs['attention_mask'])
            c, m = c[0].tolist(), m[0].tolist()
        return Prediction(c, m, [], len(full) > self.max_length)
