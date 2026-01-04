import joblib
import numpy as np

model = joblib.load("nids_model.pkl")
X_test, y_test = joblib.load("test_split.pkl")

sample = np.array([X_test[0]])
result = model.predict(sample)

if result == 0:
    print("Normal Traffic")
else:
    print("Intrusion Detected 🚨")
