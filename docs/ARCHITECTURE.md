# Architecture and design decisions

```mermaid
flowchart TD
    UI[Operator dashboard] --> API[Authenticated FastAPI]
    API --> N[Conservative normalization]
    N --> F[Fast multi-head model]
    F --> R{Confident and supported?}
    R -->|No| S[Second-stage model or abstain]
    R -->|Yes| C[Versioned calibration]
    S --> C
    C --> P[Policy and release guards]
    P --> A[Decision and audit record]
    A --> H[Human review and appeals]
    H --> D[Adjudicated training candidates]
```

The pipeline computes class logits (hate/offensive/neutral) and six independent label logits. Softmax applies only to the class head; sigmoid applies independently to multi-label outputs. A text can contain both a threat and an insult.

## Deliberate improvements to the proposed design

1. **Partial-label supervision.** Dataset labels do not align perfectly. Blank labels become -1 and are masked from the loss. They are not negatives. The six-label loss uses clipped positive-class weights. The three-class head uses ordinary cross entropy; weighted/focal class-head loss is a later experiment.
2. **Four splits, not reused validation.** Train, calibration, threshold tuning and final test have separate roles. GroupShuffleSplit protects author/thread boundaries; exact normalized duplicate text is removed. Contradictory duplicate annotations cause a failure requiring adjudication. Near duplicates and cross-source identity linking still need audit.
3. **Conservative normalization.** Unicode compatibility normalization, invisible-character removal and URL/handle placeholders preserve emoji and negation. Global leetspeak conversion and character-spacing collapse were deliberately avoided because they can change benign text. No trained obfuscation robustness is claimed.
4. **Unknown means review.** The current language helper is a routing hint; Latin-script text remains unknown unless the caller declares its language. Caller declarations are not independent verification. Use a validated language-ID component before allowing untrusted public callers to influence auto-action eligibility.
5. **Version-bound calibration.** Calibration is keyed by checkpoint version, including a weights digest. INT8 export produces a new version and invalidates approval. This avoids accidentally reusing temperatures for different deployed outputs.
6. **Abstention before enforcement.** Missing escalation model, unsupported language, truncation, non-approved model, missing calibration and head disagreement prevent auto actions. Inference exceptions return HTTP 503, not fabricated ALLOW responses.
7. **Privacy-aware review.** Prediction metadata is stored by default; raw text and token highlights are not. Optional text retention stores regex-redacted text. External source-system references are still necessary for real review when text retention is off.
8. **No silent retraining.** Reviewer decisions are policy outcomes, not necessarily hate/toxicity annotations. Feedback export marks records for taxonomy adjudication and holdout isolation.
9. **No ephemeral heavy job execution.** SQLite jobs run in a separate worker. This is a bounded single-worker design with restart recovery; migrate to PostgreSQL and a durable distributed task broker for multi-worker scale.
10. **Spreadsheet injection defense.** UI CSV downloads prefix strings starting with formula markers, including those preceded by whitespace. Downloaded original columns are namespaced to avoid overwriting user data with model outputs.

## Decision semantics

| Outcome | Meaning |
|---|---|
| ALLOW | Below every label's review threshold, with all release guards satisfied |
| REVIEW | Uncertain score or any validation/support guard requires a person |
| BLOCK | At least one high threshold met with approved model and policy |
| FLAG | Approved high-confidence obscene-only result; route according to community policy |

The suggested decision is shown separately for operator experimentation. It must never be treated as the effective decision by downstream enforcement. Threats have a lower review threshold, but these provisional values are illustrative, not calibrated policy recommendations.

## Why SQLite and Streamlit first?

They let you run and understand the entire system on a Mac without operating a cluster. SQLite WAL, short transactions and a serial inference lock suit a local workbench. They are not a claim of distributed production readiness. The code boundaries let a later release replace persistence, auth and jobs without rewriting the ML pipeline.
