# Model card — v0.1 engineering delivery

**Release status:** local prototype, not approved for automated enforcement.

**Default model:** deterministic `demo-rules-v1`. It recognizes a few illustrative tokens and emits fixed logits. It does not understand hate speech, intent, negation, quotations, protected identity targeting, sexual context or code mixing. No real trained checkpoint is included.

**Optional architecture:** shared pretrained encoder, masked mean pooling, dropout, 3-class linear head and 6-label linear head. Fine-tuning uses observed-label masked BCE plus observed-class cross entropy. Native PyTorch or CPU ONNX INT8 inference is supported by the adapter.

**Intended use:** C-DAC learning, system demonstration, annotation workflow development, and future properly evaluated moderation research.

**Excluded current use:** autonomous account sanctions, emergency assessment, legal determinations, or claims of fairness/accuracy/production readiness.

| Evidence | Current status |
|---|---|
| Real dataset training | Not performed |
| Real held-out macro-F1 / per-label PR-AUC | Not measured |
| English vs Hinglish quality | Not measured |
| Identity/dialect false positive rates | Not measured |
| Calibration ECE on real data | Not measured |
| Cascade vs single-model accuracy/cost | Not measured |
| Production p50/p95 / throughput | Not measured |
| Offline tiny-model integration | See `reports/ml_smoke.json` and verification record |
| Functional behavior tests | See `reports/verification.txt` |

**Known failure modes:** lexical matches on benign quoted words; missed obfuscation, indirect threats, sarcasm and implicit hate; unavailable conversation context; imperfect PII detection; language hint errors; truncation; source/domain shift; stale or misconfigured policy. Demo identity-only templates avoid triggering its tiny lexicon, but that is not a fairness audit.

**Explainability:** demo highlights are explicit rule matches. The optional Captum script uses Layer Integrated Gradients on the float model's target logit and reports the convergence delta. The baseline affects attribution. Token scores do not establish intent or causality, and they are not validated human rationales. No attention-based faithfulness claim is made. Rationale IOU/token-F1 against HateXplain is pending.

**Release requirements:** fill all missing evidence with reproducible reports on authorized data, assess per-language and subgroup behavior, test the final cascade with calibrated routing thresholds, verify quantized parity, approve operating thresholds and review capacity, and complete operational controls. Keep raw experimental probabilities away from irreversible actions until this is done.
