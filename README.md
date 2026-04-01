# Credit Card Fraud Detection

A machine learning project that detects fraudulent credit card transactions using a Decision Tree classifier, with a Flask web frontend for real-time and batch predictions.

---

## Project Structure

```
├── Code/
│   ├── Data Preprocessing and Balancing.ipynb   # Data cleaning, scaling, SMOTE balancing
│   └── Traning.ipynb                            # Model training and evaluation
├── frontend/
│   ├── app.py                                   # Flask API server
│   ├── requirements.txt                         # Python dependencies
│   ├── sample_transactions.csv                  # Sample raw transactions for testing
│   ├── sample_transactions_scaled.csv           # Sample scaled transactions for testing
│   └── templates/
│       └── index.html                           # Web UI
└── models/
    ├── decision_tree_model.pkl                  # Trained Decision Tree model (v1)
    └── decision_tree_modelp1.pkl                # Trained Decision Tree model (v2, used by app)
```

---

## Dataset

This project uses the **Credit Card Fraud Detection** dataset from Kaggle.

**Download it here:**
[https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud?resource=download](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud?resource=download)

After downloading, place `creditcard.csv` inside the `Code/` folder:

```
Code/
└── creditcard.csv   ← place it here
```

The dataset contains 284,807 transactions with 30 features (Time, V1–V28, Amount) and a binary `Class` label (0 = Legitimate, 1 = Fraud).

---

## Replicating the Training Pipeline

### 1. Prerequisites

- Python 3.8+
- Jupyter Notebook

Install dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn joblib
```

### 2. Data Preprocessing (`Code/Data Preprocessing and Balancing.ipynb`)

Run this notebook first. It performs:

- Loading `creditcard.csv`
- Dropping nulls and duplicates
- Filtering valid class labels
- Undersampling the majority class (20,000 legitimate + 492 fraud)
- Scaling features with `StandardScaler`
- Train/test split
- Applying **SMOTE** on the training set only to balance classes
- Saving `train_balanced_v2.csv` and `test_real_v2.csv`

### 3. Model Training (`Code/Traning.ipynb`)

Run this notebook after preprocessing. It:

- Loads the pre-split datasets (`train_balanced_v2.csv`, `test_real_v2.csv`)
- Trains a **Decision Tree** classifier
- Evaluates accuracy, precision, recall, and F1-score
- Saves the trained model to `models/decision_tree_modelp1.pkl`

---

## Running the Web App

### Install dependencies

```bash
pip install -r frontend/requirements.txt
```

### Start the Flask server

```bash
cd frontend
python app.py
```

Then open [http://localhost:5000](http://localhost:5000) in your browser.

### Features

- **Single transaction analysis** — fill in the 30 feature fields (or paste a CSV row) and get an instant fraud/legitimate prediction with confidence score.
- **Batch CSV analysis** — upload a CSV file with multiple transactions and get a full report including fraud rate, accuracy (if labels are present), and a per-row breakdown.

---

## Tech Stack

- **ML:** scikit-learn (Decision Tree), imbalanced-learn (SMOTE)
- **Backend:** Flask, joblib, NumPy, pandas
- **Frontend:** Vanilla HTML/CSS/JS
