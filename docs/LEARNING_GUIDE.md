# How this project works — beginner guide

Aagman, think of the system as a C-DAC data pipeline with an ML decision step. Input text is the incoming record, preprocessing prepares it, models produce evidence, policy chooses an action, and the audit table records what happened.

## 1. What happens when you click Analyze?

1. Streamlit reads the text and chosen language. It sends JSON to FastAPI with the API key.
2. FastAPI checks the key, quota, text length and empty-input rules. Invalid requests stop before inference.
3. `normalize()` removes invisible formatting characters, replaces URLs/mentions and collapses whitespace. It deliberately keeps words like “not” and emoji.
4. The fast backend generates three class logits and six independent label logits. In demo mode these come from fixed rules; in transformer mode they come from the encoder and learned heads.
5. Calibration divides logits by version-specific temperatures before softmax/sigmoid. Temperature scaling can adjust confidence but cannot fix a fundamentally poor classifier.
6. The cascade checks whether stage 1 is clearly safe/toxic. Uncertain, unsupported or truncated examples try stage 2. Missing stage 2 leads to review.
7. Policy compares label scores against low/high thresholds, then applies release guards. Demo mode always needs review.
8. The store writes an ID, timestamp, score/action metadata and versions. Text is absent by default. The response returns to Streamlit for display.

## 2. Why are there two heads?

A single-label head chooses one of hate, offensive or neutral using softmax. A multi-label head estimates each category independently with sigmoid. “This is an insult and a threat” can activate multiple labels; forcing those into one mutually exclusive choice loses information.

Shared encoder means both tasks use the same learned text representation. `MultiHead.forward()` gets token vectors, averages only non-padding tokens, applies dropout during training, then passes the result to both linear heads.

## 3. What are logits, probabilities and thresholds?

Logits are unconstrained model outputs. Softmax makes class scores sum to one. Sigmoid maps each binary logit to a value between zero and one. Those numbers are not automatically reliable probabilities. Calibration compares predictions with known outcomes on separate data. A threshold is a policy operating choice: lowering the threat threshold sends more potential threats to review, often increasing false positives too.

The Threshold lab takes *your tuning predictions*, not fabricated curves. It calculates precision, recall, F1 and simple FP/FN costs for 101 thresholds. A low estimated cost is not permission to enforce that point; fairness and review workload also matter.

## 4. Why are missing labels special?

Suppose Davidson says a post is offensive. It does not necessarily tell us whether it is sexual_explicit. Assigning zero would manufacture a negative annotation. The loader uses -1 for unknown; `masked_loss()` removes that position from loss calculation. The same principle applies when the class label is unavailable.

## 5. Why four data splits?

Train updates weights. Calibration fits temperatures. Tuning selects thresholds and candidate configurations. Test estimates final generalization after choices are fixed. If you keep changing the model because of test results, the test is no longer an independent test. Author/thread grouping prevents one author's related records appearing on both sides where IDs are available.

## 6. What do review and appeals do?

A moderator records a decision and a reason. An appeal adds another event rather than deleting the earlier history. In this prototype all reviewers use one configured reviewer key, so the actor is the key role. Production accountability needs individual login identities. An override from BLOCK to ALLOW is a policy decision; it does not automatically tell us which toxicity labels are correct.

## 7. What happens to CSV jobs?

Immediate mode sends batches from the browser session to the API. Durable mode writes a redacted job to SQLite, and a separate worker claims it. Progress updates after each row. The final result replaces the stored input payload. If the worker stops, the next single worker resets interrupted jobs and retries. Do not start multiple workers with this recovery scheme.

## 8. What do tests actually prove?

Functional tests verify rules such as “unknown language must not auto-allow,” “predictor keys cannot review,” “unknown labels contribute no gradient,” and “author groups cannot overlap across splits.” Tiny-model integration verifies saving, reloading, inference, calibration, ONNX and attribution wiring. None of these establish real moderation accuracy. That needs authentic held-out examples and human-reviewed labels.

## 9. Suggested learning order

First run demo mode and inspect the JSON. Then read `core.py` and compare one input with its reasons. Next use Bulk CSV and the review history. Run tests and change one policy threshold locally. Read the canonical dataset schema before obtaining data. Finally train a small English baseline, examine errors, and only then expand to a multilingual cascade.

For an interview, explain what you measured, what failed and what remains unknown. Do not claim trained Hinglish support or millisecond latency from the architecture alone.
