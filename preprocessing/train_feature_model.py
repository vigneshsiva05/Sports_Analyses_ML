
import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load biomechanical datasets
X_train = pd.read_csv("dataset/X_feature_train.csv")
X_test = pd.read_csv("dataset/X_feature_test.csv")

y_train = pd.read_csv("dataset/y_feature_train.csv").squeeze("columns")
y_test = pd.read_csv("dataset/y_feature_test.csv").squeeze("columns")

print("Training biomechanical Random Forest...")

# Model
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_split=10,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# Train
model.fit(X_train, y_train)

# Predict
train_predictions = model.predict(X_train)
test_predictions = model.predict(X_test)

# Evaluate
print("\n========== MODEL RESULTS ==========")

print(
    "Training accuracy:",
    round(accuracy_score(y_train, train_predictions) * 100, 2),
    "%"
)

print(
    "Testing accuracy:",
    round(accuracy_score(y_test, test_predictions) * 100, 2),
    "%"
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        test_predictions,
        target_names=["Bad Form", "Good Form"]
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

# Save separately from original model
Path("models").mkdir(exist_ok=True)

joblib.dump(
    {
        "model": model,
        "feature_columns": list(X_train.columns)
    },
    "models/pushup_biomechanical_model.joblib"
)

print("\nModel saved successfully!")
print("TRAINING COMPLETED!")
