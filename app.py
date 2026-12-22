from flask import Flask, render_template, request
import pandas as pd
import joblib
from pathlib import Path
from urllib.parse import urlsplit
import re
import ipaddress
from feature_extraction import extract_features
from dynamic_explanation import generate_explanations

app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / 'models'

models = {
    'Logistic Regression': joblib.load(MODEL_DIR / 'Logistic_Regression.pkl'),
    'Random Forest': joblib.load(MODEL_DIR / 'Random_Forest.pkl'),
    'Gradient Boosting': joblib.load(MODEL_DIR / 'Gradient_Boosting.pkl')
}
feature_names = joblib.load(MODEL_DIR / 'feature_names.pkl')


def validate_hostname(hostname):
    try:
        ipaddress.ip_address(hostname)
        return
    except ValueError:
        pass
    try:
        hostname = hostname.encode('idna').decode('ascii')
    except UnicodeError:
        raise ValueError('Invalid hostname.')
    hostname = hostname.removesuffix('.')
    if len(hostname) > 253 or any(
        not re.fullmatch(r'[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?', label)
        for label in hostname.split('.')
    ):
        raise ValueError('Invalid hostname.')


@app.route('/', methods=['GET', 'POST'])
def index():
    results = []
    url = ''
    error = None
    explanation_error = None
    explanations = None
    selected_model = None

    if request.method == 'POST':
        url = request.form.get('url', '').strip()
        selected_model = request.form.get('explain_model')
        try:
            # Validate URL
            if not url:
                raise ValueError('Please enter a URL.')
            if len(url) > 8192:
                raise ValueError('URL is too long.')
            if any(c.isspace() for c in url):
                raise ValueError('URL must not contain spaces.')
            parsed = urlsplit(url)
            if parsed.scheme.lower() not in ('http', 'https') or not parsed.hostname:
                raise ValueError('Enter a valid HTTP or HTTPS URL.')
            validate_hostname(parsed.hostname)

            # Extract URL features
            features = extract_features(url)
            if features is None:
                raise ValueError('Unable to extract URL features.')
            input_data = pd.DataFrame([features], columns=feature_names)
            if input_data.isna().any().any():
                raise ValueError('Required features are missing.')

            # Predict using all three models
            for name, model in models.items():
                prediction = int(model.predict(input_data)[0])
                probabilities = model.predict_proba(input_data)[0]
                phishing_index = list(model.classes_).index(0)
                phishing_probability = probabilities[phishing_index] * 100
                status = 'Phishing' if prediction == 0 else 'Legitimate'
                results.append({
                    'model': name,
                    'prediction': status,
                    'probability': round(phishing_probability, 2)
                })

            # Generate explanations on demand
            if selected_model:
                if selected_model not in models:
                    explanation_error = 'Invalid model selected.'
                else:
                    try:
                        explanations = generate_explanations(models[selected_model], input_data)
                    except Exception:
                        explanation_error = 'Unable to generate explanations. Check the application logs.'
                        app.logger.exception('Explanation generation error')
        except ValueError as e:
            error = str(e)
            results = []
        except Exception:
            error = 'Prediction failed. Check the application logs.'
            app.logger.exception('Prediction error')
            results = []

    return render_template(
        'index.html', url=url, results=results, error=error,
        explanations=explanations, selected_model=selected_model,
        explanation_error=explanation_error
    )


if __name__ == '__main__':
    print('=' * 60)
    print('PHISHING URL DETECTION SYSTEM')
    print('Dynamic SHAP and LIME integration')
    print('Flask application started')
    print('=' * 60)
    app.run(host='127.0.0.1', port=5000, debug=False)

