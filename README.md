# Guardrail — Hate Speech & Toxicity Moderation Workbench

**Aagman Tiwari · C-DAC PGCP-BDA portfolio project · v0.1 · 29 October 2026**

A runnable engineering prototype with a FastAPI moderation service, Streamlit dashboard, review/appeal audit trail, durable CSV worker and optional multi-head transformer training pipeline.

**Honest status:** the default backend is a small deterministic rule fixture for demonstrating the product. It is NOT a trained hate-speech detector. No real moderation weights, fairness results, Hinglish accuracy, deployment certification or production latency claims are bundled. Every demo prediction goes to human REVIEW. Transformer training, calibration, quantization and attribution are implemented as executable commands. See the verification report for what was actually executed.

## Start here on your MacBook Air M2

Use native macOS Python **3.11 or 3.12**, preferably 3.12. Do not use the Ubuntu VM's Python 3.14 for this project. A virtual environment keeps this project's libraries separate from your other C-DAC projects.

Open the extracted `toxicity-detector` folder in VS Code, then run in its terminal:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
python -m scripts.setup_env
set -a
source .env
set +a
python -m uvicorn api.main:create_app --factory --host 127.0.0.1 --port 8000 --workers 1
```

`setup_env` creates random, distinct predictor and reviewer keys and refuses to overwrite an existing `.env`. Keep it private. The API stays running in this terminal. Open a **second terminal** in the same folder:

```bash
source .venv/bin/activate
python -m streamlit run app/dashboard.py --server.address 127.0.0.1
```

Open **http://127.0.0.1:8501**, paste a key from your local `.env` into the sidebar, and test a post. Use the reviewer key for Analytics, Review & appeals and durable jobs. API documentation: **http://127.0.0.1:8000/docs**. On the Swagger UI, provide `x-api-key` for each protected operation.

Expected result for `You are an idiot.` with language `en`: mode `demo`, decision `REVIEW`, suggested decision `BLOCK`, rule-match highlighting. The scores are synthetic fixtures, not confidence estimates. This is intentional.

## What each page does

| Page | Available behavior |
|---|---|
| Live tester | Scores, routing stage, selected model/policy version, reasons, demo token highlights |
| Bulk CSV | Text-column selection; immediate batches; optional durable jobs; formula-neutralized CSV download |
| Threshold lab | Precision, recall, F1 and cost curves from supplied tuning predictions; no silent live policy change |
| Review & appeals | Reviewer-only append-only application records with decision, reason and timestamp |
| Analytics | Actual stored workflow counts and daily UTC volume; not estimated prevalence |
| Project status | Current capability and limitations |

## Docker demo

```bash
python -m scripts.setup_env
docker compose up --build
```

The Docker configuration is for **demo mode**, binds ports to localhost and runs as an unprivileged user. Docker itself was not executed in the creation environment. ML images need the `ml` extras and read-only checkpoint mounts; those are intentionally not downloaded during a demo build.

## Optional durable CSV processing

Immediate batches work without text retention. Durable jobs need persisted inputs. Set `STORE_TEXT=true` in `.env`, restart the API, and run a third terminal with the same environment:

```bash
source .venv/bin/activate
set -a
source .env
set +a
python -m scripts.worker
```

Alternatively: `docker compose --profile jobs up --build`. Exactly **one API process and one worker** are supported. Jobs persist in SQLite; startup resets interrupted running jobs to queued. They retry from the beginning. The worker does not create per-row live-prediction audit records, so job rows do not enter the review queue or live analytics. Downloaded CSV outputs preserve input columns with namespaces; durable inputs are redacted first. A CSV is not anonymized merely because email/phone regexes ran.

## Train real models

Install optional dependencies only when ready; these are much larger:

```bash
python -m pip install -e '.[ml]'
```

1. Obtain permitted datasets yourself and record license, source, version and intended use in `docs/DATASHEET.md`.
2. Convert approved Jigsaw or Davidson CSVs with `scripts.ingest`. For HateXplain/HASOC, annotate into the documented canonical schema; no automatic adapter is claimed.
3. Audit labels and conflicting duplicate texts. Do not merge missing labels into negative labels.
4. Split once into train/calibration/tuning/test. Use an actual author/thread ID where available.
5. Fine-tune a stage-1 encoder and, separately, a multilingual stage-2 encoder.
6. Export INT8 **before** fitting the deployment calibration; export changes the model version and resets validation.
7. Fit temperatures on calibration data, tune thresholds/routing on tuning data, and run the frozen test once for the chosen candidate.

Example commands (replace the input path with a licensed dataset):

```bash
python -m scripts.ingest --source jigsaw --input data/private/jigsaw_train.csv --out data/private/canonical.csv
python -m scripts.split_data data/private/canonical.csv --out data/private/splits
python -m scripts.train --train data/private/splits/train.csv --out models/stage1
python -m scripts.train --train data/private/splits/train.csv --encoder FacebookAI/xlm-roberta-base --out models/stage2
python -m scripts.export_onnx models/stage1
python -m scripts.predict_dataset --model models/stage1 --data data/private/splits/calibration.csv --out reports/stage1_cal
python -m scripts.calibrate reports/stage1_cal.npz --out models/calibration.json
python -m scripts.predict_dataset --model models/stage1 --data data/private/splits/tuning.csv --calibration models/calibration.json --out reports/stage1_tuning
python -m scripts.evaluate reports/stage1_tuning.csv --out reports/stage1_tuning_metrics.json
```

**Important:** Jigsaw alone does not supervise the three-class head or sexual_explicit. Its imported rows intentionally leave those labels blank. The strict calibration command will refuse sparse/unobserved heads. You need sufficiently annotated data covering both heads (and all six labels), or a deliberately revised deployed taxonomy. Do not fill missing labels with zero just to make calibration run. English-only training does not establish Hinglish capability, even with XLM-R.

Repeat prediction/calibration for stage 2; the calibration command merges distinct model-version entries into the same JSON. Use `--mlflow` on training to record a local MLflow run if installed. The scripts do not automatically select the best checkpoint: compare candidates on development data and keep the final test untouched.

Enable inference with local checkpoints by setting `.env`:

```dotenv
MODEL_MODE=transformer
STAGE1_PATH=models/stage1
STAGE2_PATH=models/stage2
CALIBRATION_PATH=models/calibration.json
```

Keep `auto_actions=false` until release gates in `docs/OPERATIONS.md` pass. Only after review, mark the exact checkpoint manifest `validated=true`, enable approved languages in policy and enable auto actions. This manifest flag is a local operator declaration, not a cryptographic certification. Protect artifacts with filesystem/deployment permissions.

## Useful commands

```bash
python -m pytest -q
python -m ruff check .
python -m scripts.smoke_ml
python -m scripts.explain models/stage1 --text 'A post to inspect' --label toxicity
python -m scripts.benchmark --n 50
python -m scripts.drift reports/reference.csv reports/current.csv
python -m scripts.export_feedback --out data/private/feedback_candidates.jsonl
```

The ML smoke command uses a random tiny BERT entirely offline to test wiring; its metrics say nothing about real-world moderation quality. The attribution command uses the float checkpoint; after INT8 deployment it explains the float counterpart, not exact INT8 behavior.

## Project map

- `src/toxicity/core.py`: normalization, conservative language hints, policy, cascade.
- `src/toxicity/model.py`: shared encoder, two heads, masked loss, PyTorch/ONNX backend.
- `src/toxicity/evaluation.py`: observed-label metrics, reliability bins, subgroup AUCs, threshold costs.
- `src/toxicity/store.py`: persistence, redaction, review history, retention.
- `api/main.py`: validated API inputs, authentication, role restrictions, metrics, jobs.
- `app/dashboard.py`: six-page operator interface.
- `scripts/`: data adapters, grouped splits, training, calibration, export, explanations, worker, monitoring utilities.
- `tests/`: unit, behavioral, API, data leakage and optional ML checks.
- `docs/PROJECT_JOURNAL.md`: what we did, why, how, status and next work.
- `docs/LEARNING_GUIDE.md`: beginner-friendly request flow and implementation explanation.

## Boundaries before public deployment

No trained language ID, Redis cache, distributed queue, Kubernetes deployment, live Grafana stack, automatic retraining, institutional SSO, tamper-proof audit storage or legal-compliance certification is claimed. Those need additional implementation and deployment review. Text length is capped at 4,000 characters; tokenizer truncation forces review. API rate limiting is per key role, per process; add gateway limits, body-size limits and tenant isolation before public exposure.

No one should be automatically penalized based on this demo. See `docs/MODEL_CARD.md`, `docs/DATASHEET.md` and `docs/OPERATIONS.md`.
