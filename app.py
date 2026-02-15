"""
Unified Flask backend for merged IDS project.
Provides endpoints to:
- /health
- /login (demo)
- /models (GET list)
- /models/<name>/metrics
- /models/<name>/features
- /predict (POST) { model: 'linear_svm'|'rf', features... }
- /upload (POST form-data file + model)
- /train (POST) trigger training (requires simple token)

Run: python app.py
"""
import os
import io
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Model directory
BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ))
MODEL_DIR = os.path.join(BASE, 'model')
os.makedirs(MODEL_DIR, exist_ok=True)

# Artifact names
ARTIFACTS = {
    'linear_svm': {
        'model': os.path.join(MODEL_DIR, 'linear_svm_model.pkl'),
        'scaler': os.path.join(MODEL_DIR, 'scaler_linear_svm.pkl'),
        'imputer': os.path.join(MODEL_DIR, 'imputer_linear_svm.pkl'),
        'features': os.path.join(MODEL_DIR, 'features_linear_svm.pkl'),
        'metrics': os.path.join(MODEL_DIR, 'metrics_linear_svm.pkl')
    },
    'rf': {
        'model': os.path.join(MODEL_DIR, 'rf_model.pkl'),
        'features': os.path.join(MODEL_DIR, 'features_rf.pkl'),
        'metrics': os.path.join(MODEL_DIR, 'metrics_rf.pkl')
    }
}

# Demo auth
DEMO_USERNAME = os.environ.get('DEMO_USER', 'admin')
DEMO_PASSWORD = os.environ.get('DEMO_PASS', 'password')
DEMO_TOKEN = 'demo-token'


# Helpers
def load_model_artifacts(name):
    if name not in ARTIFACTS:
        raise ValueError('Unknown model: ' + str(name))
    a = ARTIFACTS[name]
    if not os.path.exists(a['model']) or not os.path.exists(a['features']):
        raise RuntimeError('Artifacts for model {} not found. Run /train or python train_all.py'.format(name))
    
    model = joblib.load(a['model'])
    features = joblib.load(a['features'])
    scaler = None
    imputer = None
    if name == 'linear_svm':
        try:
            scaler = joblib.load(a['scaler'])
        except Exception:
            scaler = None
        try:
            imputer = joblib.load(a['imputer'])
        except Exception:
            imputer = None
    metrics = joblib.load(a['metrics']) if os.path.exists(a['metrics']) else {'accuracy': 0, 'test_samples': 0}
    return {'model': model, 'features': features, 'scaler': scaler, 'imputer': imputer, 'metrics': metrics}


# Routes
@app.route('/health')
def health():
    return jsonify({'status': 'ok'})


@app.route('/login', methods=['POST'])
def login():
    data = request.get_json() or {}
    user = data.get('username')
    pwd = data.get('password')
    if user == DEMO_USERNAME and pwd == DEMO_PASSWORD:
        return jsonify({'token': DEMO_TOKEN})
    return jsonify({'error': 'Invalid credentials'}), 401


@app.route('/models')
def models():
    result = {}
    for name in ARTIFACTS:
        available = os.path.exists(ARTIFACTS[name]['model']) and os.path.exists(ARTIFACTS[name]['features'])
        metrics = None
        if os.path.exists(ARTIFACTS[name].get('metrics', '')):
            try:
                metrics = joblib.load(ARTIFACTS[name]['metrics'])
            except Exception:
                metrics = None
        result[name] = {'available': available, 'metrics': metrics}
    return jsonify(result)


@app.route('/models/<name>/features')
def get_features(name):
    try:
        data = load_model_artifacts(name)
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    return jsonify({'features': data['features']})


@app.route('/models/<name>/metrics')
def get_metrics(name):
    try:
        data = load_model_artifacts(name)
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    return jsonify(data['metrics'])


@app.route('/predict', methods=['POST'])
def predict():
    payload = request.get_json() or {}
    model_name = payload.get('model')
    if model_name not in ARTIFACTS:
        return jsonify({'error': 'Invalid or missing model name'}), 400
    try:
        data = load_model_artifacts(model_name)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

    features = data['features']
    model = data['model']
    scaler = data['scaler']
    imputer = data['imputer']

    try:
        x = np.array([float(payload.get(f, 0)) for f in features]).reshape(1, -1)
    except Exception:
        return jsonify({'error': 'Invalid feature values.'}), 400

    if imputer is not None:
        try:
            x = imputer.transform(x)
        except Exception:
            pass
    if scaler is not None:
        x = scaler.transform(x)

    pred = int(model.predict(x)[0])
    probs = None
    if hasattr(model, 'predict_proba'):
        probs = model.predict_proba(x).tolist()[0]
    return jsonify({'prediction': pred, 'probabilities': probs, 'features_used': features})


@app.route('/upload', methods=['POST'])
def upload():
    model_name = request.form.get('model')
    if not model_name or model_name not in ARTIFACTS:
        return jsonify({'error': 'Provide model=form-data field (linear_svm or rf)'}), 400
    try:
        data = load_model_artifacts(model_name)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

    features = data['features']
    model = data['model']
    imputer = data['imputer']
    scaler = data['scaler']

    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    f = request.files['file']
    try:
        df = pd.read_csv(f)
    except Exception as e:
        return jsonify({'error': 'Failed to read CSV: ' + str(e)}), 400

    for col in features:
        if col not in df.columns:
            df[col] = np.nan

    X = df[features].values
    if imputer is not None:
        try:
            X = imputer.transform(X)
        except Exception:
            pass
    if scaler is not None:
        X = scaler.transform(X)

    preds = model.predict(X)
    df['prediction'] = preds.astype(int)

    out = io.StringIO()
    df.to_csv(out, index=False)
    out.seek(0)
    return send_file(io.BytesIO(out.getvalue().encode('utf-8')), mimetype='text/csv', as_attachment=True, download_name='predictions.csv')


@app.route('/train', methods=['POST'])
def train():
    token = (request.headers.get('Authorization') or '').replace('Bearer ', '')
    if token != DEMO_TOKEN:
        return jsonify({'error': 'Unauthorized'}), 401
    try:
        from train_all import main as train_main
        train_main()
    except Exception as e:
        return jsonify({'error': 'Training failed: ' + str(e)}), 500
    return jsonify({'status': 'training started/completed'})


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5020)
