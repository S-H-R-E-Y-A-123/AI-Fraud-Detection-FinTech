# AI-Based Banking Fraud & Anomaly Detection Simulator

## Application: AI Banking Risk Analyzer

An AI-powered FinTech application that analyzes banking transactions for unusual behavioral patterns using unsupervised machine learning.

The system uses an Isolation Forest model to detect transaction anomalies, assigns a risk level, identifies understandable risk factors, and recommends an appropriate banking action.

> **Important:** This application is an educational simulation. A detected anomaly represents unusual transaction behavior and does not confirm that a transaction is fraudulent.

---

## Project Overview

The application follows the workflow:

**Transaction Input → Feature Engineering → AI Anomaly Detection → Risk Assessment → Explanation → Banking Recommendation**

The system provides two main modules:

### 1. Transaction Analyzer

Users can enter transaction details such as:

- Transaction amount
- Account balance
- Transaction type
- Transaction channel
- Customer age
- Customer occupation
- Transaction duration
- Login attempts
- Transaction date and time
- Account
- Device
- Location

The AI model analyzes the transaction and provides:

- Anomaly status
- Anomaly score
- Risk level
- Explainable risk factors
- Recommended banking action

### 2. Analytics Dashboard

The dashboard provides an overview of transaction behavior, including:

- Total transactions
- Normal transactions
- Detected anomalies
- Average transaction amount
- Transaction pattern distribution
- Transactions by channel
- Anomaly score distribution
- Most suspicious transactions

---

## Machine Learning Approach

The project uses **unsupervised anomaly detection** because the dataset does not contain an explicit fraud label.

### Algorithm

**Isolation Forest**

Isolation Forest is suitable for identifying unusual observations in transaction data by isolating observations that differ significantly from the overall behavioral pattern.

Model configuration:

- Number of estimators: 200
- Contamination: 5%
- Random state: 42

### Features Used

#### Numerical Features

- TransactionAmount
- AccountBalance
- CustomerAge
- TransactionDuration
- LoginAttempts
- TransactionHour
- IsNightTransaction
- AccountTransactionCount
- DeviceAccountCount
- LocationAccountCount

#### Categorical Features

- TransactionType
- Channel
- CustomerOccupation

Categorical variables are one-hot encoded and numerical variables are standardized before being passed to the Isolation Forest model.

---

## Explainable Risk Assessment

The application provides human-readable contextual risk factors alongside the model's anomaly result.

Examples include:

- Transaction amount is unusually high
- Multiple login attempts detected
- Transaction occurred during unusual hours
- Transaction uses an unfamiliar device
- Transaction occurred from an unfamiliar location
- Account shows unusually frequent transaction activity

These explanations are contextual indicators and should not be interpreted as proof of fraud.

---

## Risk Levels

The anomaly score is converted into three simple risk categories:

| Risk Level | Condition | Recommended Action |
|---|---|---|
| LOW | Normal anomaly score | Approve transaction |
| MEDIUM | Moderately unusual | Require additional verification |
| HIGH | Strongly unusual | Temporarily block and investigate |

---

## Dataset

The project uses a simulated banking transaction dataset containing **2,512 transactions** and **16 original attributes**.

The dataset contains information related to:

- Transaction details
- Customer information
- Account behavior
- Devices
- Locations
- Transaction channels
- Login activity

The dataset does not contain a direct fraud label, so the project uses unsupervised anomaly detection rather than supervised fraud classification.

The `PreviousTransactionDate` field was excluded from modeling because its values were inconsistent with the transaction dates in the dataset.

---

## Technology Stack

- **Python**
- **Pandas**
- **NumPy**
- **Scikit-learn**
- **Isolation Forest**
- **Streamlit**
- **Plotly**
- **Joblib**
- **Pytest**
- **Docker**

---

## Project Structure

```text
AI-Fraud-Detection-FinTech/
│
├── app.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
├── README.md
│
├── data/
│   └── transactions.csv
│
├── models/
│   └── fraud_model.joblib
│
├── src/
│   ├── __init__.py
│   ├── model.py
│   ├── prediction.py
│   ├── preprocessing.py
│   └── risk.py
│
├── tests/
│   ├── __init__.py
│   ├── test_model_output.py
│   └── test_prediction.py
│
└── docs/
    └── project_report.pdf