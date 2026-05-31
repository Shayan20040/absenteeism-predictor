# 🏢 Employee Absenteeism Predictor

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-F7931E?logo=scikit-learn&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

> End-to-end ML project — from raw HR data to a production-ready REST API.  
> Predicts whether an employee is at **high risk of excessive absenteeism** using Logistic Regression.

---

## 📌 Project Overview

Employee absenteeism is a significant cost driver for organisations. This project builds a
binary classifier that flags employees at high risk of being _excessively absent_, enabling
HR teams to intervene proactively.

**Key design decisions:**

- Target defined as **above-median absence hours** — keeps classes balanced without arbitrary thresholds
- **CustomScaler** — scales only continuous features; leaves binary/dummy features unchanged
- Three low-weight features dropped after coefficient analysis (Day of Week, Daily Workload, Distance to Work)
- Preprocessing logic shared between training and serving via `src/data/preprocess.py`

---

## 🗂 Project Structure

```
absenteeism-predictor/
│
├── data/
│   ├── raw/                          # Place Absenteeism_data.csv here (git-ignored)
│   └── processed/                    # Saved model & scaler artifacts (git-ignored)
│
├── notebooks/
│   └── 01_eda_and_modeling.ipynb     # Full analysis, feature engineering & training walkthrough
│
├── src/
│   ├── data/
│   │   └── preprocess.py             # All preprocessing logic (shared by training & API)
│   ├── models/
│   │   ├── custom_scaler.py          # CustomScaler (sklearn-compatible transformer)
│   │   ├── train.py                  # Training pipeline — run to retrain model
│   │   └── absenteeism_model.py      # AbsenteeismModel class (original module, cleaned up)
│   └── api/
│       ├── main.py                   # FastAPI application
│       ├── schemas.py                # Pydantic v2 request/response models
│
├── tests/
│   └── test_api.py                   # pytest unit & integration tests
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🔬 Methodology

### Feature Engineering Pipeline

```
Raw CSV → Drop ID → Encode Reasons (4 groups) → Extract Date Features
       → Binary Education → Create Target (above median) → Drop low-weight features
```

| Feature                | Transformation                                                              |
| ---------------------- | --------------------------------------------------------------------------- |
| **Reason for Absence** | 28 ICD-10 codes → 4 binary groups (diseases / pregnancy / injuries / admin) |
| **Date**               | Parsed → Month Value (1–12) + Day of Week (0–6), then dropped               |
| **Education**          | Ordinal 1–4 → binary 0/1 (high-school vs higher)                            |
| **Target**             | Hours > dataset median → 1 (Excessive), else 0                              |
| **Dropped**            | Day of Week, Daily Work Load Average, Distance to Work (low coefficient)    |

### CustomScaler

Wraps sklearn's `StandardScaler` but applies it **only to continuous features**.
Binary/dummy columns (`Reason_1–4`, `Education`) are passed through unchanged —
standardising 0/1 features would distort their meaning.

---

## 📊 Results

| Metric         | Value                           |
| -------------- | ------------------------------- |
| Train Accuracy | ~0.77                           |
| Test Accuracy  | ~0.74                           |
| Class Balance  | ~50/50 (by median-based target) |

> Exact values depend on your data. Run the notebook to reproduce.

**Top predictors (by odds ratio):**

- `Reason_1` (disease-related absence) — strong positive effect
- `Transportation Expense` — higher cost → higher risk
- `Age` — older employees show slightly higher risk
- `Children` — employees with more children show elevated risk

---

## 🚀 Quickstart

### 1 · Clone & Install

```bash
git clone https://github.com/shayan20040/absenteeism-predictor.git
cd absenteeism-predictor

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2 · Add Data

```
data/raw/Absenteeism_data.csv
```

Expected columns: `ID`, `Reason for Absence`, `Date`, `Transportation Expense`,
`Distance to Work`, `Age`, `Daily Work Load Average`, `Body Mass Index`,
`Education`, `Children`, `Pets`, `Absenteeism Time in Hours`

### 3 · Train the Model

```bash
python -m src.models.train
```

Saves `model` and `scaler` to `data/processed/`.

### 4 · Run the API

```bash
uvicorn src.api.main:app --reload
```

API live at **http://localhost:8000**  
Interactive docs at **http://localhost:8000/docs**

---

## 🌐 API Reference

### `GET /health`

```json
{ "status": "ok", "model_loaded": true, "version": "1.0.0" }
```

### `POST /predict`

**Request:**

```json
{
  "Reason for Absence": 15,
  "Date": "07/07/2015",
  "Transportation Expense": 289,
  "Distance to Work": 36,
  "Age": 33,
  "Daily Work Load Average": 239.554,
  "Body Mass Index": 30.0,
  "Education": 1,
  "Children": 2,
  "Pets": 1
}
```

**Response:**

```json
{
  "probability": 0.7821,
  "prediction": 1,
  "risk_label": "High Risk"
}
```

### `POST /predict/batch`

Send `{ "records": [ ... ] }` with up to 200 employee records.  
Returns individual predictions plus aggregate high/low risk counts.

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

Tests cover: health check, single prediction (valid + invalid inputs),
batch prediction structure & limits, preprocessing unit functions.

---

## 🔭 Potential Improvements

- **Stronger model** — Random Forest, Gradient Boosting, or XGBoost
- **Hyperparameter tuning** — `GridSearchCV` over regularisation strength (`C`)
- **Better interpretability** — SHAP values per prediction
- **Employee aggregation** — aggregate absence patterns per employee over time
- **Containerisation** — Dockerfile + docker-compose
- **CI/CD** — GitHub Actions: lint → test → deploy

---

## 🛠 Tech Stack

| Layer         | Technology                                         |
| ------------- | -------------------------------------------------- |
| Language      | Python 3.11                                        |
| Data          | pandas, NumPy                                      |
| ML            | scikit-learn (Logistic Regression, StandardScaler) |
| Visualisation | matplotlib, seaborn                                |
| API           | FastAPI, Pydantic v2, Uvicorn                      |
| Testing       | pytest, httpx                                      |
| Code quality  | black, ruff                                        |

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
