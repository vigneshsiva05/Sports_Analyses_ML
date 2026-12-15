
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    balanced_accuracy_score,
    f1_score
)


# ==========================================
# FILE PATHS
# ==========================================

INPUT = Path("dataset/pushup_temporal_features.csv")
MODEL_OUTPUT = Path("models/pushup_video_classifier.pkl")


# ==========================================
# LOAD DATASET
# ==========================================

print("Loading video-level dataset...")

df = pd.read_csv(INPUT)

print("Total videos:", len(df))
print("Labels:")
print(df["label"].value_counts())


# ==========================================
# PREPARE FEATURES
# ==========================================

X = df.drop(columns=["video_name", "label"])
y = df["label"]

categorical_features = ["camera_angle"]

numerical_features = [
    column for column in X.columns
    if column not in categorical_features
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "camera",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numbers",
            "passthrough",
            numerical_features
        )
    ]
)


# ==========================================
# TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining videos:", len(X_train))
print("Testing videos:", len(X_test))


# ==========================================
# DEFINE MODELS
# ==========================================

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=500,
        max_depth=10,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=500,
        max_depth=10,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}


# ==========================================
# CROSS-VALIDATION ON TRAINING DATA
# ==========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = {}

print("\n========== CROSS-VALIDATION RESULTS ==========")

for name, classifier in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1
    )

    results[name] = scores.mean()

    print(
        f"{name}: "
        f"Mean F1 = {scores.mean():.4f}, "
        f"Std = {scores.std():.4f}"
    )


# ==========================================
# SELECT BEST MODEL
# ==========================================

best_name = max(results, key=results.get)
best_classifier = models[best_name]

print("\nSelected model:", best_name)


# ==========================================
# FINAL TRAINING
# ==========================================

final_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", best_classifier)
])

print("\nTraining final model...")

final_model.fit(X_train, y_train)


# ==========================================
# TEST EVALUATION
# ==========================================

predictions = final_model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
balanced_accuracy = balanced_accuracy_score(y_test, predictions)
macro_f1 = f1_score(y_test, predictions, average="macro")

print("\n========== FINAL TEST RESULTS ==========")

print(f"Accuracy: {accuracy:.4f}")
print(f"Balanced Accuracy: {balanced_accuracy:.4f}")
print(f"Macro F1 Score: {macro_f1:.4f}")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions, labels=["bad", "good"]))


# ==========================================
# SAVE MODEL
# ==========================================

MODEL_OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

joblib.dump(final_model, MODEL_OUTPUT)

print("\nModel saved:", MODEL_OUTPUT)

print("\nVIDEO-LEVEL MODEL TRAINING COMPLETED!")
