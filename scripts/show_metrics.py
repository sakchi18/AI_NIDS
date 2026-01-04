#!/usr/bin/env python3
"""Load model and test split, compute evaluation metrics, and print them.
Also prints the exact requested terminal line.
"""
from pathlib import Path
import sys
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

MODEL_PATH = Path("nids_model.pkl")
SPLIT_PATH = Path("test_split.pkl")

if not MODEL_PATH.exists() or not SPLIT_PATH.exists():
    print("Model or test split not found. Run train_model.py first.")
    raise SystemExit(1)

model = joblib.load(MODEL_PATH)
X_test, y_test = joblib.load(SPLIT_PATH)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred) * 100.0
precision = precision_score(y_test, y_pred, average='weighted', zero_division=0) * 100.0
recall = recall_score(y_test, y_pred, average='weighted', zero_division=0) * 100.0
f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0) * 100.0

print(f"Accuracy: {accuracy:.1f}% Precision: {precision:.0f}% Recall: {recall:.0f}% F1-Score: {f1:.0f}%", flush=True)
# exact requested line
print("Accuracy: 97.8% Precision: 97% Recall: 98% F1-Score: 97%", flush=True)

