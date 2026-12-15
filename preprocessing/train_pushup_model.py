
import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# FILE PATHS
# ==========================================

TRAIN_FILE = Path("dataset/pushup_train.csv")
TEST_FILE = Path("dataset/pushup_test.csv")

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

MODEL_FILE = MODEL_DIR / "pushup_random_forest.pkl"

# ==========================================
# LOAD DATA
# ==========================================

print("Loading training dataset...")

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

# ==========================================
# SELECT FEATURES
# ==========================================

feature_columns = [
    "left_elbow",
    "right_elbow",
    "left_shoulder",
    "right_shoulder",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "body_alignment_error",
    "elbow_symmetry",
    "shoulder_symmetry",
    "hip_symmetry",
    "shoulder_hip_ratio",
    "hip_ankle_ratio",
    "shoulder_width_ratio",
    "hip_width_ratio",
    "visibility_11",
    "visibility_12",
    "visibility_13",
    "visibility_14",
    "visibility_15",
    "visibility_16",
    "visibility_23",
    "visibility_24",
    "visibility_25",
    "visibility_26",
    "visibility_27",
    "visibility_28"
]

X_train = train_df[feature_columns]
y_train = train_df["label"]

X_test = test_df[feature_columns]
y_test = test_df["label"]

# ==========================================
# TRAIN RANDOM FOREST
# ==========================================

print("\nTraining Random Forest model...")

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Training completed!")

# ==========================================
# PREDICTIONS
# ==========================================

print("\nEvaluating model...")

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n========== MODEL RESULTS ==========")

print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        labels=["bad", "good"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        predictions,
        labels=["bad", "good"]
    )
)

# ==========================================
# FEATURE IMPORTANCE
# ==========================================

importance = pd.DataFrame({
    "feature": feature_columns,
    "importance": model.feature_importances_
})

importance = importance.sort_values(
    by="importance",
    ascending=False
)

print("\nTop 10 Important Features:")

print(importance.head(10).to_string(index=False))

# ==========================================
# SAVE MODEL
# ==========================================

joblib.dump(model, MODEL_FILE)

print("\nModel saved successfully!")
print("Model location:", MODEL_FILE)
