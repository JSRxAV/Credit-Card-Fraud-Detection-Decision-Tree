from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import pandas as pd
import io
import os

app = Flask(__name__)

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    '../models/decision_tree_modelp1.pkl'
)
model = joblib.load(MODEL_PATH)

FEATURES = ['Time', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9',
            'V10', 'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18',
            'V19', 'V20', 'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27',
            'V28', 'Amount']

@app.route('/')
def index():
    return render_template('index.html', features=FEATURES)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        values = [float(data[f]) for f in FEATURES]
        arr = np.array(values).reshape(1, -1)
        prediction = int(model.predict(arr)[0])
        proba = model.predict_proba(arr)[0]
        return jsonify({
            'prediction': prediction,
            'label': 'FRAUD' if prediction == 1 else 'Legitimate',
            'confidence': round(float(max(proba)) * 100, 2)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/predict-csv', methods=['POST'])
def predict_csv():
    try:
        file = request.files.get('file')
        if not file:
            return jsonify({'error': 'No file uploaded'}), 400

        df = pd.read_csv(io.StringIO(file.read().decode('utf-8')))

        # Drop Class column if present
        has_labels = 'Class' in df.columns
        y_true = df['Class'].tolist() if has_labels else None
        df = df.drop(columns=['Class'], errors='ignore')

        # Keep only model features in correct order
        missing = [f for f in FEATURES if f not in df.columns]
        if missing:
            return jsonify({'error': f'Missing columns: {missing}'}), 400

        X = df[FEATURES].values
        preds   = model.predict(X).tolist()
        probas  = model.predict_proba(X).tolist()

        total     = len(preds)
        n_fraud   = sum(preds)
        n_legit   = total - n_fraud

        rows = []
        for i, (p, pr) in enumerate(zip(preds, probas)):
            row = {'row': i + 1, 'prediction': p,
                   'label': 'Fraud' if p == 1 else 'Legitimate',
                   'confidence': round(float(max(pr)) * 100, 2)}
            if has_labels:
                row['actual'] = int(y_true[i])
            rows.append(row)

        result = {
            'total': total,
            'fraud': n_fraud,
            'legitimate': n_legit,
            'fraud_pct': round(n_fraud / total * 100, 2),
            'rows': rows
        }

        # Accuracy metrics if labels present
        if has_labels:
            from sklearn.metrics import accuracy_score, classification_report
            y_pred = preds
            result['accuracy'] = round(accuracy_score(y_true, y_pred) * 100, 2)
            report = classification_report(y_true, y_pred,
                         target_names=['Legitimate', 'Fraud'],
                         output_dict=True, zero_division=0)
            result['report'] = {
                'Legitimate': {k: round(v, 3) for k, v in report['Legitimate'].items()},
                'Fraud':      {k: round(v, 3) for k, v in report['Fraud'].items()}
            }

        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 400


if __name__ == '__main__':
    app.run(debug=True)
