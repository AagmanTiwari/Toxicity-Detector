# Project journal — what we did, what we are doing, how we did it

**Project:** Guardrail: Hate Speech & Toxicity Moderation Workbench  
**Owner:** Aagman Tiwari  
**Delivery:** v0.1, 29 October 2026  
**Current state:** runnable engineering prototype; real-data training and production validation pending.

This file is the ongoing source of truth. Update it whenever the project changes. It does not update automatically while the assistant is idle. Each later entry should record the date, objective, changed files, commands/tests, measured result, limitations and next step.

## Work completed in this delivery

| Work | What we did | Why | How / where |
|---|---|---|---|
| Repository | Packaged a Python 3.11–3.13 project with optional ML dependencies | Run locally without downloading large weights | pyproject.toml, README, setup_env.py |
| Preprocessing | Conservative Unicode/URL/handle normalization and PII redaction helper | Preserve context; limit stored identifiers | core.py |
| Inference | Added two-stage routing with shared two-head transformer backend and explicit demo fixture | Separate product testing from ML-quality claims | core.py, model.py |
| Policy | Added per-label thresholds, model-version output and abstention guards | Avoid unsafe automation when confidence/support is not established | configs/policy.json |
| Data | Added Jigsaw/Davidson adapters and canonical schema | Avoid incompatible dataset label assumptions | ingest.py, DATASHEET.md |
| Splits | Group-aware train/calibration/tuning/test, duplicate conflict detection, hashes | Reduce leakage and prevent accidental overwrite | split_data.py |
| Training | Shared encoder, masked missing-label loss, positive weights, seed, optional MLflow | Reproducible multi-task training path | train.py, model.py |
| Calibration | Class and per-label temperatures keyed by exact model version | Separate raw outputs from confidence claims | calibrate.py |
| Evaluation | Per-label metrics, reliability bins, subgroup FPR/AUC, BPSN/BNSP | Measure errors and subgroup behavior | evaluation.py, evaluate.py |
| Explainability | Demo rule spans; optional Captum Layer Integrated Gradients with delta | Make explanation method explicit | explain.py |
| Serving | Authenticated FastAPI, batch prediction, metrics, health, validated inputs | Provide a real service boundary | api/main.py |
| Product | Live tester, CSV, threshold lab, reviews/appeals, analytics, status | Demonstrate usable moderation operations | app/dashboard.py |
| Persistence | SQLite WAL, metadata-first audit, opt-in redacted text, retention | Support durable local workflow and privacy defaults | store.py |
| Jobs | Persistent single-worker CSV queue and restart recovery | Avoid losing queued jobs with API restarts | worker.py |
| Optimization | ONNX export + dynamic INT8; new version/approval reset | Benchmark real optimized artifacts later | export_onnx.py |
| Feedback | Export reviewed examples for adjudication | Prevent policy decisions becoming false training labels | export_feedback.py |
| MLOps scaffolding | Docker/Compose, functional CI, regression gate utility, Prometheus config/alerts, score drift utility | Establish a reproducible deployment path | Dockerfile, .github, monitoring, scripts |
| Documentation | Architecture, model card, dataset sheet, operations, learning guide and this journal | Explain what/why/how and distinguish measured from planned | docs/ |

## Verification

See `reports/verification.txt` for executed test output and `reports/ml_smoke.json` for the offline integration result. The tiny-model smoke deliberately uses random weights and authored synthetic rows. It verifies implementation only. No real dataset training, production benchmark, Docker deployment or real fairness audit is implied.

## Current work / next critical milestone

**Next milestone: a credible real-data English baseline with documented errors.** Obtain a licensed corpus, inspect its labels, create a dataset record, fill the deployed taxonomy's missing annotations or narrow the taxonomy explicitly, split once, train stage 1 and publish an honest held-out report. This requires dataset selection/rights and sufficient annotated data; no authentic dataset was supplied in this request.

## Remaining work, explicitly not claimed complete

| Priority | Work | Completion evidence |
|---|---|---|
| P0 | Dataset rights, provenance and label audit | Completed DATASHEET plus sampled annotation decisions |
| P0 | Train real English checkpoint | Reproducible artifacts, train checksum, loss history and error analysis |
| P0 | Evaluate/calibrate full deployed taxonomy | Coverage counts, PR-AUC/F1, ECE/reliability; no unsupported labels |
| P1 | Hinglish/Devanagari/code-mixed data and model | Separate real test slices and language-ID evaluation |
| P1 | Full cascade validation | Final routed accuracy, coverage, stage share, latency and fairness |
| P1 | Rationale evaluation and behavioral corpus | Human-rationale token-F1/IOU; negation/quote/obfuscation results |
| P1 | Shadow rollout and human capacity | Named reviewers, review SLA, appeal procedure and measured workload |
| P2 | Distributed production services | PostgreSQL, durable broker, Redis cache with tenant/model/policy keys, SSO and global quotas |
| P2 | Full monitoring/registry | Grafana dashboards, alert delivery, immutable model registry, protected promotion |
| P2 | Retraining orchestration | Adjudication, consent, leakage checks and regression gates before deployment |
| P2 | Broader product features | Excel export, time-series toxicity estimates from appropriate labels, source-aware repeat-offender analysis |

## Acceptance boundaries

“Implemented” means source exists and the noted verification passes. “Validated model” requires measured quality on independent real examples. “Production-ready” requires both model evidence and deployment controls. These are separate milestones.

## Resume wording appropriate now

“Built a moderation engineering workbench with FastAPI, a review/appeal audit trail, batch CSV processing, configurable cascade routing, and executable multi-head transformer training, calibration and ONNX export pipelines.”

After real training/evaluation, replace this with a measured statement containing dataset, test size, metric, language coverage, hardware and latency. Never fill X ms or fairness results from targets.

## Template for next update

- Date and objective:
- User-visible change:
- Files/commands:
- Data/model/policy versions:
- Verification and measured results:
- Known limitations:
- Next action:

## Final verification update — 29 October 2026

56 tests passed, including all six dashboard pages, API authorization, durable jobs, review/appeal history, data splitting, calibration helpers and optional multi-head gradient checks. Ruff and Python compilation passed. Offline tiny-model training, inference, calibration, evaluation, Captum attribution and INT8 reload passed. See reports for evidence. One upstream FastAPI/Starlette TestClient deprecation warning was emitted; it did not fail testing. Docker and real moderation-quality evaluations were not executed.
