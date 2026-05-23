"""
LungGuard AI - Flask Web Application
Lung Cancer Risk Prediction with SHAP Explainability
"""

from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import json
import shap
import os

app = Flask(__name__)

# ── Load Model Artifacts ─────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, 'models', 'random_forest_model.joblib'))

with open(os.path.join(BASE_DIR, 'models', 'feature_config.json'), 'r') as f:
    config = json.load(f)

FEATURE_ORDER = config['feature_order']
ENERGY_MEAN = config['scaler']['energy_level_mean']
ENERGY_STD = config['scaler']['energy_level_std']
FEATURE_LABELS = config['feature_labels']
FEATURE_TOOLTIPS = config.get('feature_tooltips', {})

# Initialize SHAP TreeExplainer (once at startup)
explainer = shap.TreeExplainer(model)

print(f"[OK] Model loaded: {config['model_info']['name']}")
print(f"     Accuracy: {config['model_info']['accuracy']}, F1: {config['model_info']['f1_score']}, AUC: {config['model_info']['auc_roc']}")
print(f"     Features: {FEATURE_ORDER}")


# ── Routes ───────────────────────────────────────────────────────

@app.route('/')
def index():
    """Serve the main prediction page."""
    return render_template('index.html')


@app.route('/config', methods=['GET'])
def get_config():
    """Return feature configuration for the frontend."""
    return jsonify({
        'feature_order': FEATURE_ORDER,
        'feature_labels': FEATURE_LABELS,
        'feature_tooltips': FEATURE_TOOLTIPS,
        'model_info': config.get('model_info', {})
    })


@app.route('/predict', methods=['POST'])
def predict():
    """Run prediction and return risk probability + SHAP explanation."""
    try:
        data = request.get_json()

        if not data:
            return jsonify({'success': False, 'error': 'No input data provided'}), 400

        # Build feature vector in exact training order
        features = []
        raw_inputs = {}
        for feat in FEATURE_ORDER:
            val = float(data.get(feat, 0))
            raw_inputs[feat] = val
            if feat == 'ENERGY_LEVEL':
                val = (val - ENERGY_MEAN) / ENERGY_STD
            features.append(val)

        X = pd.DataFrame([features], columns=FEATURE_ORDER)

        # ── Prediction ───────────────────────────────────────────
        prob = float(model.predict_proba(X)[0][1])

        if prob < 0.3:
            risk_level = 'Low'
            risk_color = '#22c55e'
            risk_advice = 'Your risk factors suggest a lower probability of pulmonary disease. Continue maintaining healthy habits and attend regular check-ups.'
        elif prob < 0.6:
            risk_level = 'Moderate'
            risk_color = '#f59e0b'
            risk_advice = 'Some risk factors are present. Consider consulting a healthcare professional for a thorough evaluation and personalized guidance.'
        else:
            risk_level = 'High'
            risk_color = '#ef4444'
            risk_advice = 'Multiple significant risk factors detected. We strongly recommend seeking professional medical consultation for further assessment.'

        # ── SHAP Explanation ─────────────────────────────────────
        shap_explanation = explainer(X)

        # SHAP 0.51+ returns Explanation object
        # For binary classifier: .values has shape (1, n_features, 2)
        # We want class 1 (positive/disease) values
        sv_all = shap_explanation.values
        if sv_all.ndim == 3:
            # Shape: (n_samples, n_features, n_classes) → pick class 1
            sv = sv_all[0, :, 1]
        elif sv_all.ndim == 2:
            sv = sv_all[0]
        else:
            sv = sv_all.flatten()

        shap_data = []
        for i, feat in enumerate(FEATURE_ORDER):
            # Format raw input for display
            raw = raw_inputs[feat]
            if feat == 'SMOKING':
                display_val = ['Never', 'Former', 'Current'][int(raw)]
            elif feat == 'GENDER':
                display_val = 'Male' if int(raw) == 1 else 'Female'
            elif feat == 'ENERGY_LEVEL':
                display_val = f'{raw:.0f}'
            else:
                display_val = 'Yes' if int(raw) == 1 else 'No'

            shap_data.append({
                'feature': feat,
                'label': FEATURE_LABELS.get(feat, feat),
                'shap_value': round(float(sv[i]), 4),
                'input_value': raw,
                'display_value': display_val
            })

        # Sort by absolute SHAP value (most impactful first)
        shap_data.sort(key=lambda x: abs(x['shap_value']), reverse=True)

        # ── Generate Summary Text ────────────────────────────────
        top_risk = [s for s in shap_data if s['shap_value'] > 0][:3]
        top_protect = [s for s in shap_data if s['shap_value'] < 0][:3]

        summary_parts = []
        if top_risk:
            factors = ', '.join([f"**{s['label']}** ({s['display_value']})" for s in top_risk])
            summary_parts.append(f"Key risk-increasing factors: {factors}.")
        if top_protect:
            factors = ', '.join([f"**{s['label']}** ({s['display_value']})" for s in top_protect])
            summary_parts.append(f"Protective factors: {factors}.")

        return jsonify({
            'success': True,
            'probability': round(prob, 4),
            'percentage': round(prob * 100, 1),
            'risk_level': risk_level,
            'risk_color': risk_color,
            'risk_advice': risk_advice,
            'shap_values': shap_data,
            'summary': ' '.join(summary_parts),
            'model_info': config.get('model_info', {})
        })

    except ValueError as e:
        return jsonify({'success': False, 'error': f'Invalid input value: {str(e)}'}), 400
    except Exception as e:
        return jsonify({'success': False, 'error': f'Prediction failed: {str(e)}'}), 500


# ── Run Server ───────────────────────────────────────────────────

if __name__ == '__main__':
    print("\n[*] Starting LungGuard AI server...")
    print("    Open http://localhost:5000 in your browser\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
