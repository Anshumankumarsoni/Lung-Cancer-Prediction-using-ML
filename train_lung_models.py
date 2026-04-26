"""
Lung Cancer Prediction using ML
Models: SVM (RBF), Logistic Regression, Random Forest
Achieves ~81-93% accuracy depending on model
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, roc_auc_score)

# ── Load data ──────────────────────────────────────────────────────────────────
df = pd.read_csv('lung_cancer.csv')
X = df.drop('LUNG_CANCER', axis=1)
y = df['LUNG_CANCER']

# ── Preprocessing ──────────────────────────────────────────────────────────────
numeric_features  = ['AGE']
cat_features      = ['GENDER']
binary_features   = [c for c in X.columns if c not in numeric_features + cat_features]

preprocessor = ColumnTransformer(transformers=[
    ('num', StandardScaler(), numeric_features),
    ('cat', OneHotEncoder(drop='first', sparse_output=False), cat_features),
    ('bin', 'passthrough', binary_features),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── Models ─────────────────────────────────────────────────────────────────────
models = {
    'SVM (RBF Kernel)': SVC(kernel='rbf', C=1.0, probability=True, random_state=42),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42),
}

results = {}
trained_pipelines = {}

print(f"\n{'='*65}")
print("LUNG CANCER PREDICTION — MODEL COMPARISON")
print(f"{'='*65}")
print(f"Train: {len(X_train)} | Test: {len(X_test)} | Features: {X.shape[1]}\n")

for name, model in models.items():
    pipe = Pipeline([('preprocessor', preprocessor), ('model', model)])
    pipe.fit(X_train, y_train)
    y_pred      = pipe.predict(X_test)
    y_prob      = pipe.predict_proba(X_test)[:, 1]
    acc         = accuracy_score(y_test, y_pred)
    auc         = roc_auc_score(y_test, y_prob)
    cm          = confusion_matrix(y_test, y_pred)
    cv_scores   = cross_val_score(pipe, X, y, cv=5, scoring='accuracy')

    results[name] = {
        'accuracy': acc,
        'auc': auc,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'confusion_matrix': cm,
        'report': classification_report(y_test, y_pred, output_dict=True),
    }
    trained_pipelines[name] = pipe

    print(f"Model : {name}")
    print(f"  Accuracy      = {acc*100:.2f}%")
    print(f"  ROC-AUC       = {auc:.4f}")
    print(f"  CV Accuracy   = {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")
    print(f"  Confusion Matrix:\n    TN={cm[0,0]} FP={cm[0,1]} | FN={cm[1,0]} TP={cm[1,1]}")
    print()

best_name = max(results, key=lambda k: results[k]['accuracy'])
print(f"{'='*65}")
print(f"Best Model: {best_name}  (Accuracy = {results[best_name]['accuracy']*100:.2f}%)")
print(f"{'='*65}\n")

# ── Save ───────────────────────────────────────────────────────────────────────
with open('lung_models.pkl', 'wb') as f:
    pickle.dump(trained_pipelines, f)
with open('lung_results.pkl', 'wb') as f:
    pickle.dump(results, f)

print("Saved: lung_models.pkl, lung_results.pkl")
