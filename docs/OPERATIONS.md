# Operations, deployment and release gates

## API contract

All routes except `/health` and OpenAPI/docs require `X-API-Key`. The configured predictor key supports inference, policy reading and metrics. A separate reviewer key additionally accesses reviews, appeals, analytics, jobs and purge. The prototype uses one shared reviewer identity (`reviewer-key`); real named-moderator auditing requires OIDC/SSO and individual principals.

| Method | Route | Purpose |
|---|---|---|
| POST | /v1/predict | One post, optional declared language |
| POST | /v1/predict/batch | 1–100 posts |
| POST | /v1/explain | Prediction plus demo evidence; expensive model IG remains offline |
| GET | /health | Process/model loaded status; not a quality/readiness certification |
| GET | /metrics | Prometheus counters, latency and score histograms |
| GET | /v1/policy | Effective policy and content digest |
| GET/POST | /v1/reviews, /v1/reviews/{id} | Recent records and append-only application review/appeal events |
| GET | /v1/analytics | Retained decision totals and daily UTC volume |
| POST/GET | /v1/jobs, /v1/jobs/{id} | Durable CSV submission and progress/results |
| POST | /v1/admin/purge | Apply configured retention to predictions, reviews and jobs |

Validation rejects blank/overlong posts, oversized batches, malformed CSVs and invalid thresholds. API exceptions do not echo input text. Do not log request bodies at a reverse proxy.

## Retention and security boundaries

Raw prediction text is off by default. Redacted text and CSV input persistence are opt-in. Regex redaction covers common email/phone/handle forms, not every PII form; names and addresses may remain. Retention runs at startup, worker iterations or the authenticated purge operation. With no worker, schedule that purge endpoint externally. SQLite deletion is logical retention cleanup, not guaranteed forensic erasure from storage, WAL or backups.

API keys have no expiry/rotation API. Role-based limits are in-process and are bypassable by adding replicas unless an external gateway enforces global quotas. Pydantic limits apply after request parsing: enforce a request-body limit at the proxy. No TLS termination, tenant isolation, authentication for a publicly exposed dashboard, CSRF review, full security assessment or encrypted backup system is bundled. Keep demo endpoints bound to localhost.

Classifier inputs are data, not executable prompts; this system invokes no instruction-following LLM. “Ignore the rules” cannot grant API privileges. It can still be an adversarial text example and must be tested for classifier robustness.

## Promotion checklist

1. Pin dependency versions after platform-specific validation, scan dependencies and retain an SBOM.
2. Record dataset license, split hashes and annotation audit in DATASHEET.
3. Train candidate checkpoint; record immutable weight digest and MLflow run.
4. Quantize a copy, compare float/INT8 errors and classification metrics, and calibrate the final backend.
5. Tune each model and cascade routing on development splits. The heavy model should also be measured on routed cases, whose distribution differs from the whole validation set.
6. Evaluate end-to-end cascade on frozen test data: per-class macro-F1, per-label precision/recall/PR-AUC, coverage/review rate, threats recall, subgroup FPR with counts/intervals, subgroup/BPSN/BNSP AUC, reliability/ECE and rationale quality where available.
7. Load-test realistic text lengths, burst sizes, cache misses and stage-2 routing rates. Record hardware, dependency versions, concurrency, warmups and end-to-end p50/p95.
8. Set reviewer capacity and escalation/appeal procedures. Define what FLAG means for the actual community.
9. Approve exact policy/weight versions. Update local manifest validation only after documented review. Protect manifests from unauthorized edits.
10. Start in shadow mode, compare reviewer outcomes, then use a staged rollout with an immediate rollback plan.

The provided `regression_gate.py` compares real per-label F1 artifacts only after matching frozen-test manifest hashes. It is not connected to demo CI because no real dataset/baseline is bundled. Add the frozen manifest SHA256 to approved report metadata and invoke the gate from a protected workflow when such artifacts exist.

## Rollback

Keep immutable checkpoint directories and calibration/policy pairs. Stop traffic or switch to review-only, restore the prior `STAGE1_PATH`, `STAGE2_PATH`, `CALIBRATION_PATH`, and `POLICY_PATH`, restart, verify health and known regression cases, then resume. `/v1` versions the schema; model versions live in each result. No `/v2` deployment or registry service exists yet.

## Monitoring

Prometheus scrape and alert examples are included, not a running monitoring stack. Load `monitoring/alerts.yml` into your Prometheus configuration explicitly using `rule_files`. The review-share alert intentionally fires in demo mode; disable it there. Score histograms and `scripts/drift.py` provide distribution-change signals. A change is not proof of accuracy loss: examine traffic mix, label prevalence and adjudicated ground truth.

Suggested Grafana panels: p50/p95 inference time, throughput, stage share, score histogram by label, effective decision counts and review volume. Error counters, queue age/service-level metrics, calibrated drift baselines and automated alert delivery remain future implementation.

## Privacy/legal preparation, not legal certification

Before real deployment, obtain current professional review of applicable privacy and platform obligations, including GDPR/India DPDP where relevant. Determine controller/processor roles, processing basis, notices, retention, deletion/access handling, children’s data, cross-border handling and appeal rights. This repository does not assert legal compliance. Reason codes are engineering explanations, not a complete statutory statement-of-reasons system.
