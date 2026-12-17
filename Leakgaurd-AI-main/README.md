# 🛡️ LeakGuard AI
### Stop Hidden Subscriptions. Save More. Spend Smarter.

LeakGuard AI is an AI-powered financial assistant that helps users detect hidden subscriptions, recurring payment leaks, and unnecessary expenses before they silently drain their money.

Built for hackathons and production-ready financial tracking, LeakGuard AI analyzes bank statements (PDF/CSV), extracts transaction features, classifies recurring subscriptions using a genuinely trained **Random Forest Machine Learning model**, and provides actionable insights to improve financial health.

---

## 🚀 Problem Statement

Millions of consumers lose significant funds every month due to:
- Forgotten subscriptions and auto-renewing memberships
- Free trials silently converting into paid tiers
- Price hikes on recurring plans unnoticed by users
- Duplicate recurring payments across different accounts
- Lack of proactive analytics in standard banking applications

---

## 💡 Solution

LeakGuard AI combines **Supervised Machine Learning (Random Forest Classifier)** with statistical pattern analysis and an automated leak score engine to:
- **Detect recurring subscriptions** from transaction frequency, interval variance, and amount stability.
- **Surface price increases** by tracking price step changes over time.
- **Flag unused subscriptions** using payment recency heuristics.
- **Compute potential monthly and annual savings**.
- **Generate comprehensive PDF leak audit reports**.

---

## 🧠 Machine Learning Architecture

```
                                  ┌───────────────────────────────┐
                                  │   Bank Statement (CSV / PDF)  │
                                  └───────────────┬───────────────┘
                                                  │
                                                  ▼
                                  ┌───────────────────────────────┐
                                  │   StatementParser (parser.py) │
                                  └───────────────┬───────────────┘
                                                  │
                                                  ▼
                                  ┌───────────────────────────────┐
                                  │ Group Transactions by Merchant│
                                  └───────────────┬───────────────┘
                                                  │
                                                  ▼
                                ┌───────────────────────────────────┐
                                │ Feature Extraction (7 Features)   │
                                │ • transaction_count  • avg_gap    │
                                │ • gap_std_days       • avg_amount │
                                │ • amount_cv          • trend_pct  │
                                │ • keyword_match                   │
                                └─────────────────┬─────────────────┘
                                                  │
                         ┌────────────────────────┴────────────────────────┐
                         │                                                 │
                         ▼                                                 ▼
               [ ML Model Available ]                            [ ML Model Missing ]
                         │                                                 │
                         ▼                                                 ▼
       ┌──────────────────────────────────┐              ┌──────────────────────────────────┐
       │   Random Forest Classifier       │              │    Rule-Based Fallback Engine    │
       │   (SimpleImputer + RF Pipeline)  │              │    (Keyword Match + Frequency)   │
       │   • Prediction: 1 (Sub) / 0      │              │    • Algorithm: Fallback         │
       │   • Confidence: e.g. 98.4%       │              │    • Confidence: 80.0%           │
       └─────────────────┬────────────────┘              └─────────────────┬────────────────┘
                         │                                                 │
                         └────────────────────────┬────────────────────────┘
                                                  │
                                                  ▼
                                  ┌───────────────────────────────┐
                                  │   Enriched Subscription List  │
                                  └───────────────┬───────────────┘
                                                  │
                                                  ▼
                                  ┌───────────────────────────────┐
                                  │ LeakScoreEngine & Dashboard   │
                                  └───────────────────────────────┘
```

---

## 🤖 Machine Learning Model: Random Forest Classifier

### 1. Algorithm Selection Rationale
A **Random Forest Classifier** was selected over alternative algorithms (such as single decision trees, logistic regression, or deep neural networks) for the following reasons:
- **Non-Linear Decision Boundaries**: Subscription detection relies on interactions between multiple non-linear features (e.g., low amount variance combined with ~30-day gaps indicates a subscription, regardless of merchant name).
- **Ensemble Robustness**: Combining 200 bootstrapped decision trees prevents overfitting to specific merchants and provides resilience against transaction date noise (such as bank holidays, leap years, and weekend delays).
- **Missing Value Handling**: Works seamlessly with `SimpleImputer(strategy='median')` for edge cases like single-transaction merchants where gap intervals are undefined (`NaN`).
- **Tabular Efficiency**: Provides high sample efficiency on structured tabular transaction features without requiring heavy GPU compute.
- **Probabilistic Calibration**: Allows extracting calibrated prediction probabilities to provide transparent confidence scores (`ml_confidence`) to users.

### 2. Feature Engineering
The model extracts 7 domain-engineered features from transaction histories grouped by merchant:

| Feature Name | Type | Description |
| :--- | :--- | :--- |
| `transaction_count` | Integer | Total number of transactions recorded for this merchant. |
| `avg_gap_days` | Float | Mean number of days elapsed between consecutive transactions. (`NaN` for single txns). |
| `gap_std_days` | Float | Standard deviation of interval days, capturing periodicity consistency. (`NaN` if < 2 gaps). |
| `avg_amount` | Float | Mean transaction charge amount. |
| `amount_cv` | Float | Coefficient of Variation ($\frac{\sigma}{\mu}$) of amounts, measuring charge stability (0.0 for identical charges). |
| `amount_trend_pct` | Float | Percentage price change from first to latest transaction: $\frac{A_{last} - A_{first}}{A_{first}} \times 100$. |
| `keyword_match` | Binary (0/1) | Whether merchant name contains known subscription terms (e.g., netflix, spotify, aws, gym). |

### 3. Feature Importances (Trained Model)
The Random Forest classifier measures feature contribution across its 200 estimators:
- **`amount_cv`** (26.05%): Amount stability is the strongest single predictor—subscriptions charge fixed recurring amounts.
- **`transaction_count`** (20.60%): Multiple transactions establish an ongoing recurring relationship.
- **`gap_std_days`** (18.93%): Low standard deviation of interval days proves consistent billing cadence.
- **`keyword_match`** (16.83%): Provides helpful prior signal for recognized subscription brands.
- **`avg_gap_days`** (8.65%): Identifies monthly (~30d), weekly (~7d), and annual (~365d) cycles.
- **`amount_trend_pct`** (7.42%): Captures controlled price increases vs. erratic discretionary swings.
- **`avg_amount`** (1.51%): General charge baseline.

---

## 📊 Training Dataset & Genuine Evaluation Results

### Dataset Structure
- **File**: `data/subscription_training_data.csv`
- **Samples**: 1,200 merchant transaction histories (600 Subscriptions, 600 Non-subscriptions).
- **Classes**: `1 = Subscription`, `0 = Non-Subscription`.
- **Validation Strategy**: `GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)` grouped strictly by merchant name. Transactions from the same merchant never cross between training and test sets, preventing data leakage.

### Measured Held-Out Test Evaluation Results
Evaluated on **308 held-out test merchant profiles** never seen during training:

| Metric | Score |
| :--- | :--- |
| **Accuracy** | **99.68%** |
| **Precision** | **99.15%** |
| **Recall** | **100.00%** |
| **F1 Score** | **99.57%** |

#### Confusion Matrix
```
                    Predicted Non-Sub (0)    Predicted Sub (1)
Actual Non-Sub (0)           190                     1
Actual Sub (1)                 0                   117
```

---

## ⚠️ Model Confidence vs. Prediction Accuracy

It is critical to distinguish between **Model Confidence** and **Model Accuracy**:
- **Model Test Accuracy (99.68%)**: Represents the global benchmark performance of the trained Random Forest classifier across the entire held-out test evaluation suite.
- **Prediction Confidence (e.g., 98.4%)**: Represents the ensemble probability output by `predict_proba()` for a specific individual merchant's transaction pattern. A confidence score of 98.4% indicates that 98.4% of the decision trees in the ensemble classified this pattern into the target class.
- **Transparency**: High confidence reflects strong consistency with typical subscription patterns (e.g., exact 30-day intervals and identical amounts). Lower confidence (e.g., 65–75%) indicates pattern ambiguity (e.g., fluctuating billing dates or irregular usage).

---

## ⚙️ How to Run the Upgraded Application

### 1. Prerequisites & Virtual Environment
Ensure Python 3.10+ is installed. Activate the project virtual environment:
```powershell
# Windows PowerShell
.\venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 3. Train or Re-train the Machine Learning Model
The model is pre-trained and saved in `models/subscription_rf.joblib`. To regenerate data and re-train from scratch:
```powershell
# Step 1: Generate synthetic training data
python data/prepare_training_data.py

# Step 2: Train Random Forest pipeline and evaluate
python train_model.py
```

### 4. Run the Automated Test Suite
Run the unit test suite verifying feature extraction, edge cases, model prediction, fallback handling, and Flask routes:
```powershell
python -m unittest -v tests/test_ml_subscription.py
```

### 5. Launch the Web Application
```powershell
python app.py
```
Open your browser and navigate to:
```
http://127.0.0.1:5000
```

### 6. Test with Sample Statement
A ready-to-use sample bank statement CSV is provided in `data/sample_statement.csv`.
1. Navigate to **Data Sources** -> **Add Data Source**.
2. Upload `data/sample_statement.csv`.
3. View the detected subscriptions with **Random Forest** attribution and prediction confidence badges on both the Dashboard and Subscriptions pages.

---

## 🌐 API Reference

### 1. Subscription List API
`GET /api/subscriptions`
Returns the active session's detected subscriptions with ML confidence metrics:
```json
{
  "total_subscriptions": 6,
  "subscriptions": [
    {
      "merchant": "Netflix Entertainment",
      "amount": 649.0,
      "frequency": "Monthly",
      "is_subscription": true,
      "ml_confidence": 100.0,
      "ml_algorithm": "Random Forest",
      "status": "Active"
    }
  ]
}
```

### 2. Direct Detection API
`POST /api/detect`
Accepts a JSON payload of transactions and returns ML classifications:
```json
// Request Body
{
  "transactions": [
    {"date": "2026-01-05", "merchant": "Netflix", "amount": 649},
    {"date": "2026-02-05", "merchant": "Netflix", "amount": 649}
  ]
}

// Response
{
  "status": "success",
  "subscriptions": [
    {
      "merchant": "Netflix",
      "frequency": "Monthly",
      "amount": 649.0,
      "is_subscription": true,
      "ml_confidence": 99.8,
      "ml_algorithm": "Random Forest"
    }
  ],
  "summary": {
    "total_subscriptions": 1,
    "monthly_cost": 649.0,
    "yearly_cost": 7788.0
  }
}
```

---

## ⚠️ Limitations & Ethical Considerations

1. **Synthetic Training Baseline**: The default model is trained on modeled transaction patterns to protect user privacy. While highly accurate on standard billing patterns, users can fine-tune the model with real consented banking records using `train_model.py`.
2. **Minimum History Requirement**: Periodicity detection requires at least 2 distinct transactions for a merchant. Single one-off transactions cannot establish recurrence without user confirmation.
3. **Privacy**: LeakGuard AI never transmits raw banking transactions to external model providers. All feature extraction and Random Forest inference run locally on the server.

---

## 👥 Team
**TechNova**
- Prajakta Patil
- Dipesh Shinde
- Jaanvi Patil
- Jayesh Patil
