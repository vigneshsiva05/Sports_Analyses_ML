
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =====================================
# FILE PATHS
# =====================================

INPUT = Path("dataset/pushup_advanced_features.csv")
MODEL_DIR = Path("models")

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# =====================================
# LOAD DATASET
# =====================================

print("Loading advanced feature dataset...")

df = pd.read_csv(INPUT)

print("Dataset shape:", df.shape)

# =====================================
# PREPARE FEATURES AND LABELS
# =====================================

metadata = [
    "video_name",
    "label",
    "camera_angle",
    "frame_number"
]

X = df.drop(columns=metadata)
y = df["label"]
groups = df["video_name"]

print("Features:", X.shape[1])
print("Classes:", y.unique())
print("Videos:", groups.nunique())

# =====================================
# GROUP-BASED TRAIN TEST SPLIT
# =====================================

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

print("\nTraining videos:", groups.iloc[train_idx].nunique())
print("Testing videos:", groups.iloc[test_idx].nunique())

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# =====================================
# TRAIN RANDOM FOREST
# =====================================

print("\nTraining Random Forest model...")

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_split=2,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Training completed!")

# =====================================
# MODEL PREDICTION
# =====================================

print("\nEvaluating model...")

predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)

print("\n========== MODEL RESULTS ==========")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        predictions,
        labels=["good", "bad"]
    )
)

# =====================================
# FEATURE IMPORTANCE
# =====================================

importance = pd.DataFrame({
    "feature": X.columns,
    "importance": model.feature_importances_
})

importance = importance.sort_values(
    by="importance",
    ascending=False
)

print("\nTop 10 Important Features:")

print(importance.head(10).to_string(index=False))

# =====================================
# SAVE MODEL
# =====================================

joblib.dump(
    {
        "model": model,
        "feature_columns": list(X.columns),
        "classes": list(model.classes_)
    },
    MODEL_DIR / "pushup_form_model.pkl"
)

print("\nModel saved successfully!")

print("Location: models/pushup_form_model.pkl")

print("\nPUSH-UP MODEL TRAINING COMPLETED!")
