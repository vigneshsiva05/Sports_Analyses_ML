
import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load prepared datasets
X_train = pd.read_csv("dataset/X_train.csv")
X_test = pd.read_csv("dataset/X_test.csv")

y_train = pd.read_csv("dataset/y_train.csv").squeeze("columns")
y_test = pd.read_csv("dataset/y_test.csv").squeeze("columns")

print("Training Random Forest model...")

# Create model
model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

# Train
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Evaluate
accuracy = accuracy_score(y_test, predictions)

print("\n========== MODEL RESULTS ==========")
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        target_names=["Bad Form", "Good Form"]
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# Save model and feature information
Path("models").mkdir(exist_ok=True)

joblib.dump(
    {
        "model": model,
        "feature_columns": list(X_train.columns)
    },
    "models/pushup_form_model.joblib"
)

print("\nModel saved: models/pushup_form_model.joblib")
print("TRAINING COMPLETED!")
