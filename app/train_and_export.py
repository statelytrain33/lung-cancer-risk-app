"""
Train the Random Forest model and export artifacts for the web application.
Replicates the exact training pipeline from WQD7001_Group8_Assignment2.ipynb.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from imblearn.over_sampling import SMOTE
import joblib
import json
import warnings
import os

warnings.filterwarnings('ignore')


def main():
    print("=" * 60)
    print("  Lung Cancer Risk Prediction - Model Training & Export")
    print("=" * 60)

    # ── 1. Load Dataset ──────────────────────────────────────────
    csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            '..', 'WQD7001_Lung_Cancer_Cleaned.csv')
    df = pd.read_csv(csv_path)
    print(f"\n[1/7] Dataset loaded: {df.shape[0]} samples, {df.shape[1]} columns")

    # ── 2. Split Features / Target ───────────────────────────────
    X = df.drop(columns=['PULMONARY_DISEASE'])
    y = df['PULMONARY_DISEASE']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"[2/7] Train-test split: {X_train.shape[0]} train, {X_test.shape[0]} test")

    # ── 3. Feature Scaling ───────────────────────────────────────
    num_cols = ['AGE', 'OXYGEN_SATURATION', 'ENERGY_LEVEL']
    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])

    # Extract ENERGY_LEVEL scaling params (index 2 in num_cols)
    energy_mean = float(scaler.mean_[2])
    energy_std = float(scaler.scale_[2])
    print(f"[3/7] Scaler fitted. ENERGY_LEVEL: mean={energy_mean:.4f}, std={energy_std:.4f}")

    # ── 4. SMOTE Oversampling ────────────────────────────────────
    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
    print(f"[4/7] SMOTE applied: {X_train_smote.shape[0]} balanced training samples")

    # ── 5. Feature Selection (Top 12) ────────────────────────────
    selector = SelectKBest(score_func=f_classif, k='all')
    selector.fit(X_train_smote, y_train_smote)
    feature_scores = pd.DataFrame({
        'Feature': X_train.columns,
        'Score': selector.scores_
    }).sort_values(by='Score', ascending=False)

    k = 12
    top_features = feature_scores['Feature'].head(k).tolist()
    X_train_sel = X_train_smote[top_features]
    X_test_sel = X_test[top_features]
    print(f"[5/7] Top {k} features selected: {top_features}")

    # ── 6. Train Random Forest with GridSearchCV ─────────────────
    print("[6/7] Training Random Forest with GridSearchCV (5-fold)...")
    rf_param_grid = {
        'n_estimators': [50, 100],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5]
    }
    rf_grid = GridSearchCV(
        RandomForestClassifier(random_state=42),
        rf_param_grid, cv=5, scoring='f1', n_jobs=-1
    )
    rf_grid.fit(X_train_sel, y_train_smote)
    best_rf = rf_grid.best_estimator_

    # Evaluate on test set
    y_pred = best_rf.predict(X_test_sel)
    y_prob = best_rf.predict_proba(X_test_sel)[:, 1]
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    print(f"       Best params: {rf_grid.best_params_}")
    print(f"       Test Accuracy: {acc:.4f}")
    print(f"       Test F1 Score: {f1:.4f}")
    print(f"       Test AUC-ROC:  {auc:.4f}")

    # ── 7. Save Artifacts ────────────────────────────────────────
    models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
    os.makedirs(models_dir, exist_ok=True)

    # Save model
    model_path = os.path.join(models_dir, 'random_forest_model.joblib')
    joblib.dump(best_rf, model_path)

    # Save feature configuration
    config = {
        'feature_order': top_features,
        'scaler': {
            'energy_level_mean': energy_mean,
            'energy_level_std': energy_std
        },
        'feature_labels': {
            'SMOKING': 'Smoking Status',
            'SMOKING_FAMILY_HISTORY': 'Family Smoking History',
            'THROAT_DISCOMFORT': 'Throat Discomfort',
            'BREATHING_ISSUE': 'Breathing Difficulties',
            'ENERGY_LEVEL': 'Energy Level',
            'STRESS_IMMUNE': 'Stress-Related Immune Issues',
            'FAMILY_HISTORY': 'Family Lung Disease History',
            'IMMUNE_WEAKNESS': 'Immune System Weakness',
            'MENTAL_STRESS': 'Mental Stress',
            'EXPOSURE_TO_POLLUTION': 'Pollution Exposure',
            'GENDER': 'Gender',
            'ALCOHOL_CONSUMPTION': 'Alcohol Consumption'
        },
        'feature_tooltips': {
            'SMOKING': 'Your current smoking status',
            'SMOKING_FAMILY_HISTORY': 'Whether close family members smoke or smoked',
            'THROAT_DISCOMFORT': 'Persistent sore throat, scratchiness, or irritation',
            'BREATHING_ISSUE': 'Shortness of breath, wheezing, or labored breathing',
            'ENERGY_LEVEL': 'Self-assessed daily energy level (lower = more fatigued)',
            'STRESS_IMMUNE': 'Whether chronic stress has weakened your immune system',
            'FAMILY_HISTORY': 'Whether close family members had lung disease',
            'IMMUNE_WEAKNESS': 'Frequent infections or slow recovery indicating weak immunity',
            'MENTAL_STRESS': 'Experiencing significant psychological or emotional stress',
            'EXPOSURE_TO_POLLUTION': 'Regular exposure to air pollution, dust, or chemical fumes',
            'GENDER': 'Biological sex',
            'ALCOHOL_CONSUMPTION': 'Regular consumption of alcoholic beverages'
        },
        'model_info': {
            'name': 'Random Forest',
            'params': {k: (v if not isinstance(v, type(None)) else 'None')
                       for k, v in rf_grid.best_params_.items()},
            'accuracy': round(acc, 4),
            'f1_score': round(f1, 4),
            'auc_roc': round(auc, 4),
            'n_features': k,
            'training_samples': int(X_train_smote.shape[0])
        }
    }

    config_path = os.path.join(models_dir, 'feature_config.json')
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2)

    model_size_kb = os.path.getsize(model_path) / 1024
    print(f"\n[7/7] Artifacts saved to {models_dir}/")
    print(f"       - random_forest_model.joblib ({model_size_kb:.1f} KB)")
    print(f"       - feature_config.json")
    print("\n" + "=" * 60)
    print("  ✅ Training and export complete!")
    print("=" * 60)


if __name__ == '__main__':
    main()
