
from flask import Flask, render_template, request
import numpy as np
import pickle
import os

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'wine_quality_rf_model.pkl')
with open(MODEL_PATH, 'rb') as f:
    artifact = pickle.load(f)
model = artifact['model']
feature_names = artifact['feature_names']

@app.route('/')
def home():
    return render_template('index.html', feature_names=feature_names, prediction=None)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        values = []
        for name in feature_names:
            v = float(request.form.get(name))
            values.append(v)
        X = np.array(values).reshape(1, -1)
        pred = int(model.predict(X)[0])
        label = 'Good Quality (>= 6)' if pred == 1 else 'Bad Quality (< 6)'
        return render_template('index.html', feature_names=feature_names, prediction=label)
    except Exception as e:
        return render_template('index.html', feature_names=feature_names, prediction=f'Error: {e}')

if __name__ == '__main__':
    # Local test: http://127.0.0.1:5000
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)), debug=True)
