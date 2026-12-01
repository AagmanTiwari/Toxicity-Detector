import hashlib
import json
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

LABELS = ('toxicity', 'insult', 'threat', 'identity_attack', 'obscene', 'sexual_explicit')
CLASSES = ('hate', 'offensive', 'neutral')


def normalize(text):
    """Conservative normalization. Keep case, emoji, punctuation and negation for the encoder."""
    text = unicodedata.normalize('NFKC', text)
    text = ''.join(c for c in text if unicodedata.category(c) != 'Cf')
    text = re.sub(r'https?://\S+', '[URL]', text)
    text = re.sub(r'(?<!\w)@\w+', '[USER]', text)
    return re.sub(r'\s+', ' ', text).strip()


def redact(text):
    text = re.sub(r'[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}', '[EMAIL]', text)
    text = re.sub(r'(?<!\w)\+?\d[\d ()-]{7,}\d(?!\w)', '[PHONE]', text)
    return re.sub(r'(?<!\w)@\w+', '[USER]', text)


def language_hint(text):
    """Conservative routing hint, NOT a trained language identifier."""
    if re.search(r'[\u0900-\u097f]', text):
        return 'hi'
    if re.search(r'\b(hai|nahi|tum|aap|kya|bahut|pagal|bewakoof)\b', text.lower()):
        return 'hinglish'
    if any(ord(c) > 127 and c.isalpha() for c in text):
        return 'unknown'
    # Latin-script language cannot be reliably identified by regex.
    return 'unknown'


def sigmoid(x):
    return 1 / (1 + math.exp(-max(-60, min(60, x))))


def softmax(values):
    exp = [math.exp(x - max(values)) for x in values]
    return [v / sum(exp) for v in exp]


@dataclass
class Prediction:
    class_logits: list
    label_logits: list
    evidence: list
    truncated: bool = False


class DemoModel:
    """Deterministic fixtures for exercising plumbing. Scores are NOT probabilities."""
    version = 'demo-rules-v1'
    validated = False
    lexicon = {'idiot': 'insult', 'stupid': 'insult', 'bewakoof': 'insult',
               'kill': 'threat', 'murder': 'threat', 'fuck': 'obscene'}

    def predict(self, text):
        logits = [-4.0] * len(LABELS)
        evidence = []
        for m in re.finditer(r'\b\w+\b', text.lower()):
            if m.group() in self.lexicon:
                label = self.lexicon[m.group()]
                logits[LABELS.index(label)] = 2.5
                logits[0] = 2.0
                evidence.append({'start': m.start(), 'end': m.end(), 'token': m.group(), 'label': label})
        return Prediction([-3, 2 if evidence else -2, -2 if evidence else 3], logits, evidence)


class Policy:
    def __init__(self, config):
        self.config = config
        if set(config['labels']) != set(LABELS):
            raise ValueError('Policy must define exactly six labels')
        for bounds in config['labels'].values():
            if not 0 <= bounds['low'] < bounds['high'] <= 1:
                raise ValueError('Require 0 <= low < high <= 1')
        if not 0 <= config['stage1_safe'] < config['stage1_toxic'] <= 1:
            raise ValueError('Invalid routing thresholds')
        self.digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    def decide(self, scores, guarded):
        high = [k for k, s in scores.items() if s >= self.config['labels'][k]['high']]
        medium = [k for k, s in scores.items() if s >= self.config['labels'][k]['low']]
        suggestion = 'BLOCK' if high else 'REVIEW' if medium else 'ALLOW'
        if guarded or not self.config['auto_actions']:
            return 'REVIEW', suggestion, medium
        # Low severity obscene-only findings can be flagged instead of blocked.
        if high and set(high) <= {'obscene'}:
            return 'FLAG', 'FLAG', medium
        return suggestion, suggestion, medium


class Cascade:
    def __init__(self, fast, slow, policy, calibration=None):
        self.fast, self.slow, self.policy = fast, slow, policy
        self.calibration = calibration or {}

    def probabilities(self, prediction, model):
        cal = self.calibration.get(model.version, {})
        class_t = cal.get('class_temperature', 1.0)
        temperatures = cal.get('label_temperatures', [1.0] * len(LABELS))
        if class_t <= 0 or len(temperatures) != 6 or any(t <= 0 for t in temperatures):
            raise ValueError('Invalid calibration artifact')
        values = prediction.class_logits + prediction.label_logits
        if len(prediction.class_logits) != 3 or len(prediction.label_logits) != 6:
            raise ValueError('Model output dimensions do not match taxonomy')
        if not all(math.isfinite(float(x)) for x in values):
            raise ValueError('Nonfinite model output')
        return softmax([v / class_t for v in prediction.class_logits]), dict(zip(
            LABELS, [sigmoid(v / t) for v, t in zip(prediction.label_logits, temperatures)]))

    def run(self, text, language=None):
        normalized = normalize(text)
        lang = language or language_hint(normalized)
        pred = self.fast.predict(normalized)
        model, stage = self.fast, 1
        cp, scores = self.probabilities(pred, model)
        safe = max(scores.values()) < self.policy.config['stage1_safe'] and cp[2] > .95
        toxic = max(scores.values()) >= self.policy.config['stage1_toxic']
        # High hate/offensive class score also prevents a premature safe exit.
        uncertain = not (safe or toxic)
        unsupported = lang not in self.policy.config['supported_languages']
        reasons = []
        if uncertain or unsupported or pred.truncated:
            if self.slow:
                model, stage = self.slow, 2
                pred = model.predict(normalized)
                cp, scores = self.probabilities(pred, model)
            else:
                reasons.append('stage2_unavailable')
        if unsupported:
            reasons.append('unsupported_or_unverified_language')
        if pred.truncated:
            reasons.append('input_truncated')
        calibrated = model.version in self.calibration
        if not calibrated:
            reasons.append('uncalibrated_model')
        if not model.validated:
            reasons.append('unvalidated_model')
        if (cp[0] >= .5 and scores['identity_attack'] < self.policy.config['labels']['identity_attack']['low']) or (cp[1] >= .5 and all(scores[k] < self.policy.config['labels'][k]['low'] for k in LABELS)):
            reasons.append('head_disagreement')
        decision, suggestion, flagged = self.policy.decide(scores, bool(reasons))
        return {'decision': decision, 'suggested_decision': suggestion, 'scores': scores,
                'class_scores': dict(zip(CLASSES, cp)), 'class_label': CLASSES[cp.index(max(cp))],
                'labels': flagged, 'reason_codes': reasons + ['score_threshold:' + x for x in flagged],
                'stage': stage, 'model_version': model.version, 'policy_version': self.policy.digest,
                'calibrated': calibrated, 'language': lang, 'language_source': 'caller' if language else 'heuristic',
                'evidence': pred.evidence, 'evidence_text': normalized,
                'explanation_method': 'rule_matches_not_model_attribution' if isinstance(model, DemoModel) else 'none',
                'mode': 'demo' if isinstance(model, DemoModel) else 'transformer'}
