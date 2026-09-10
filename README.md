# AI-Based Banking Fraud & Anomaly Detection Simulator

### Application: AI Banking Risk Analyzer

An AI-powered FinTech application that analyzes banking transactions for unusual behavioral patterns using **unsupervised machine learning**.

The system analyzes a transaction, generates an anomaly score, assigns a risk level, identifies contextual risk factors, and recommends an appropriate banking action.

> **Important:** This is an academic simulation. An anomaly indicates unusual transaction behavior and does not confirm fraud.

## Live Demo
[Open AI Banking Risk Analyzer](https://ai-banking-risk-analyzer.streamlit.app)
---

## Project Overview

The application follows:

**Transaction Input → Feature Engineering → AI Anomaly Detection → Risk Assessment → Explanation → Banking Action**

### Key Features

- AI-based transaction anomaly detection
- LOW / MEDIUM / HIGH risk assessment
- Explainable risk factors
- Automated banking recommendations
- Interactive Streamlit transaction analyzer
- Analytics dashboard
- Command-line usage examples
- Automated Pytest tests
- Docker containerization
- Saved trained ML model for reproducible inference

### Risk Assessment

| Risk Level | Interpretation | Recommended Action |
|---|---|---|
| LOW | Normal transaction pattern | Approve transaction |
| MEDIUM | Moderately unusual behavior | Require additional verification |
| HIGH | Strongly unusual behavior | Temporarily block and investigate |

---

## Machine Learning

The project uses **Isolation Forest** for unsupervised anomaly detection because the dataset does not contain an explicit fraud label.

### Model Configuration

- Algorithm: Isolation Forest
- Estimators: 200
- Contamination: 5%
- Random state: 42
- Saved model: `models/fraud_model.joblib`

The application loads the saved model for predictions instead of retraining every time it starts.

### Features Used

**Numerical features:**

- Transaction amount
- Account balance
- Customer age
- Transaction duration
- Login attempts
- Transaction hour
- Night transaction indicator
- Account transaction frequency
- Device account count
- Location account count

**Categorical features:**

- Transaction type
- Channel
- Customer occupation

Numerical features are standardized and categorical features are one-hot encoded.

---

## Dataset

The project uses a simulated banking transaction dataset containing:

- **2,512 transactions**
- **16 original attributes**
- **495 unique accounts**
- **43 locations**
- **681 devices**
- **592 IP addresses**
- **100 merchants**
- **3 transaction channels**
- **2 transaction types**
- Transaction dates from **January 2023 to January 2024**

The dataset contains transaction, customer, account, device, location, channel, and login-related information.

There is **no explicit fraud label**, so the project performs anomaly detection rather than supervised fraud classification.

The `PreviousTransactionDate` field was excluded because its values were inconsistent with the transaction dates.

---

## Explainable Risk Assessment

The application provides contextual risk indicators alongside the ML anomaly result.

Examples include:

- Unusually high transaction amount
- Multiple login attempts
- Unusual transaction hours
- Unfamiliar device
- Unfamiliar location
- Unusually frequent account activity

These factors provide understandable context but are **not proof of fraud**.

---

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Isolation Forest
- Streamlit
- Plotly
- Joblib
- Pytest
- Docker

---

## Quick Command Reference

### Python

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m streamlit run app.py
```

### Examples

```bash
python -m examples.example_usage
```

### Tests

```bash
python -m pytest
```

### Model Training

```bash
python -m src.model
```

### Docker

```bash
docker build -t ai-banking-risk .
docker run -p 8501:8501 ai-banking-risk
```

The project does not require an external database, API key, or external service to run.
