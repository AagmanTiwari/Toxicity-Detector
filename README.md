# 🛡️ Toxicity Detector — AI-Powered Content Moderation & Guardrail System

\<p align="center"> \<b>An intelligent content moderation platform for detecting potentially harmful, abusive, offensive, and threatening text.\</b> \</p>

\<p align="center"> \<img src="[https://img.shields.io/badge/Python-3.x-blue?logo=python](https://img.shields.io/badge/Python-3.x-blue?logo=python)" /> \<img src="[https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi)" /> \<img src="[https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit)" /> \<img src="[https://img.shields.io/badge/Machine%20Learning-NLP-orange](https://img.shields.io/badge/Machine%20Learning-NLP-orange)" /> \<img src="[https://img.shields.io/badge/Status-Development-yellow](https://img.shields.io/badge/Status-Development-yellow)" /> \</p>

---

## 📌 Overview

**Toxicity Detector** is an AI-powered content moderation and guardrail platform designed to identify potentially harmful content in user-generated text.

The system provides an interactive moderation dashboard and backend API to analyze individual messages, process bulk datasets, configure classification thresholds, and support human moderation decisions.

Rather than treating content moderation as a simple binary classification problem, the platform incorporates a moderation workflow with review decisions, threshold experimentation, explainability, and model evaluation capabilities.

It is designed to demonstrate how NLP and machine learning techniques can support safer digital communities and scalable content moderation systems.

## 🎯 Problem Statement

Online platforms receive enormous volumes of user-generated content every day. Harmful content, including hate speech, insults, threats, and offensive language, can negatively affect online communities.

Manual moderation is time-consuming, while automated systems can produce false positives and false negatives.

This project explores a structured approach to content moderation by combining text classification, configurable moderation policies, and human-in-the-loop review.

## ✨ Key Features

| Feature                     | Description                                                          |
| --------------------------- | -------------------------------------------------------------------- |
| 🔍 Live Text Analysis       | Analyze individual messages for potentially toxic content            |
| 📂 Bulk CSV Processing      | Process multiple text records through a batch workflow               |
| 🎚️ Threshold Lab            | Experiment with classification thresholds and moderation sensitivity |
| 👨‍⚖️ Human-in-the-Loop Review | Support review and appeal workflows for moderation decisions         |
| 📊 Analytics Dashboard      | Explore moderation and model evaluation metrics                      |
| 🧠 Explainability           | Includes tooling for investigating model predictions                 |
| ⚙️ Moderation Policies      | Configurable policy-based moderation decisions                       |
| 🔌 REST API                 | Backend services built using FastAPI                                 |
| 🖥️ Interactive Dashboard    | Streamlit-based moderation interface                                 |

## 🏗️ System Architecture

The application follows a modular architecture separating the user interface, API layer, classification logic, and supporting evaluation tools.

```mermaid
flowchart TD
    A[User / Moderator] --> B[Streamlit Dashboard]
    B --> C[FastAPI Backend]
    C --> D[Text Processing]
    D --> E[Toxicity Classification]
    E --> F[Moderation Policy Engine]
    F --> G{Decision}
    G --> H[ALLOW]
    G --> I[REVIEW]
    G --> J[BLOCK]
    I --> K[Human Review]
    E --> L[Explainability and Evaluation]
    L --> M[Analytics]
```

### Architecture Components

- **Frontend:** Streamlit dashboard for interacting with the moderation system.
- **Backend:** FastAPI for handling application requests.
- **Classification Layer:** Modular toxicity detection and prediction components.
- **Policy Engine:** Supports moderation decisions based on configured policies.
- **Evaluation:** Tools for model evaluation, calibration, error analysis, and regression checks.
- **Explainability:** Dedicated scripts for investigating model predictions.

## 🛠️ Technology Stack

| Category             | Technologies                |
| -------------------- | --------------------------- |
| Programming Language | Python                      |
| Frontend             | Streamlit                   |
| Backend              | FastAPI                     |
| API Server           | Uvicorn                     |
| Machine Learning     | Python ML ecosystem         |
| NLP                  | Natural Language Processing |
| Explainable AI       | Captum tooling              |
| Model Optimization   | ONNX export tooling         |
| Testing              | Pytest                      |
| Containerization     | Docker, Docker Compose      |
| Monitoring           | Prometheus configuration    |
| Version Control      | Git, GitHub                 |

## 📁 Project Structure

```text
Toxicity-Detector/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── api/
│   ├── __init__.py
│   └── main.py
│
├── app/
│   └── dashboard.py
│
├── configs/
│   └── policy.json
│
├── data/
│   └── examples/
│       └── bulk_demo.csv
│
├── docs/
│   ├── ARCHITECTURE.md
│   ├── DATASHEET.md
│   ├── LEARNING_GUIDE.md
│   ├── MODEL_CARD.md
│   ├── OPERATIONS.md
│   ├── PROJECT_JOURNAL.md
│   └── REFERENCES.md
│
├── models/
│
├── monitoring/
│   ├── alerts.yml
│   └── prometheus.yml
│
├── reports/
│
├── scripts/
│   ├── benchmark.py
│   ├── calibrate.py
│   ├── drift.py
│   ├── error_analysis.py
│   ├── evaluate.py
│   ├── explain.py
│   ├── export_feedback.py
│   ├── export_onnx.py
│   ├── ingest.py
│   ├── predict_dataset.py
│   ├── regression_gate.py
│   ├── setup_env.py
│   ├── smoke_ml.py
│   ├── split_data.py
│   ├── train.py
│   └── worker.py
│
├── src/
│   └── toxicity/
│       ├── __init__.py
│       ├── core.py
│       ├── evaluation.py
│       ├── model.py
│       └── store.py
│
├── tests/
│   ├── test_api.py
│   ├── test_core.py
│   ├── test_dashboard.py
│   ├── test_evaluation.py
│   └── test_ml_optional.py
│
├── .env.example
├── .gitignore
├── Dockerfile
├── compose.yaml
├── pyproject.toml
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/AagmanTiwari/Toxicity-Detector.git
cd Toxicity-Detector
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

### 4. Configure environment variables

```bash
cp .env.example .env
```

Configure the required environment variables according to your local setup.

Never commit your `.env` file or private credentials.

### 5. Start the backend

```bash
uvicorn api.main:app --reload
```

### 6. Start the frontend

Open another terminal and activate the virtual environment.

```bash
streamlit run app/dashboard.py
```

Open the dashboard:

```text
http://localhost:8501
```

**Note:** The backend startup command assumes the FastAPI application is exported as `app` from `api.main`. Verify the entry point against the source code if your local configuration differs.

## 🧪 Testing

The project includes automated tests for core functionality, API endpoints, dashboard behavior, and evaluation components.

Run the test suite:

```bash
pytest
```

Run with detailed output:

```bash
pytest -v
```

## 🔬 Machine Learning & Evaluation

The repository includes dedicated scripts for different stages of the ML workflow.

| Script               | Purpose                           |
| -------------------- | --------------------------------- |
| `train.py`           | Model training workflow           |
| `evaluate.py`        | Model evaluation                  |
| `calibrate.py`       | Prediction calibration            |
| `error_analysis.py`  | Error investigation               |
| `benchmark.py`       | Performance benchmarking          |
| `explain.py`         | Prediction explainability         |
| `export_onnx.py`     | ONNX model export                 |
| `drift.py`           | Data or prediction drift analysis |
| `regression_gate.py` | Regression checks                 |

These components provide a foundation for developing and evaluating a more reliable moderation system.

## 📊 Moderation Categories

The dashboard is designed around common toxicity-related categories:

- **Toxicity:** Overall harmful or toxic content.
- **Insult:** Insulting or abusive language.
- **Threat:** Threatening or intimidating language.
- **Obscene:** Obscene or vulgar expressions.
- **Identity Attack:** Attacks targeting identity-related characteristics.
- **Sexual Explicit:** Explicit sexual content.

Actual category coverage and model outputs depend on the configured inference implementation.

## ⚖️ Moderation Decision Workflow

The system uses three moderation outcomes:

| Decision | Description                                                 |
| -------- | ----------------------------------------------------------- |
| ALLOW    | Content can pass moderation                                 |
| REVIEW   | Content requires human verification                         |
| BLOCK    | Content should be restricted according to moderation policy |

The review workflow helps address ambiguous cases and reduces the risks of relying entirely on automated classification.

## 🔮 Future Improvements

- Integrate and validate production transformer-based toxicity classification.
- Improve multilingual and Hinglish toxicity detection.
- Expand training and evaluation datasets.
- Improve precision, recall, and F1-score through systematic experimentation.
- Implement more comprehensive human-review and appeal workflows.
- Add model monitoring and production deployment.
- Improve explainability and moderation audit trails.

## ⚠️ Current Implementation Status

The interactive dashboard supports a demo mode in which rule-based fixtures are used for demonstration.

Demo scores should not be interpreted as calibrated model probabilities or validated production predictions.

Production model performance, multilingual accuracy, and deployment readiness require independent verification and evaluation.

## 👨‍💻 Developer

**Aagman Tiwari**

B.Tech – Computer Science Engineering (Data Science)

Interested in Data Science, Machine Learning, Natural Language Processing, and Big Data Engineering.

- GitHub: [@AagmanTiwari](https://github.com/AagmanTiwari)
- Project Repository: [Toxicity-Detector](https://github.com/AagmanTiwari/Toxicity-Detector)

## ⭐ Support

If you find this project interesting, consider giving the repository a star ⭐.

Contributions, suggestions, and feedback are welcome!

---

\<p align="center">
&#x20; \<b>Building safer digital communities through intelligent content moderation.\</b>
\</p>
