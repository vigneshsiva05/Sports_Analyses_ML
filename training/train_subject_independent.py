
import pandas as pd

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load dataset

df = pd.read_csv(
    "dataset/pushup_advanced_features.csv"
)

df["subject"] = df["video_name"].str.extract(
    r"(subject_\d+)"
)

metadata = [
    "video_name",
    "label",
    "camera_angle",
    "frame_number",
    "subject"
]

X = df.drop(columns=metadata)
y = df["label"]
groups = df["subject"]

# Five-fold subject-based validation

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

fold_accuracies = []

all_actual = []
all_predictions = []

for fold, (train_idx, test_idx) in enumerate(
    splitter.split(X, y, groups), start=1
):

    print("\n========== FOLD", fold, "==========")

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    train_subjects = set(groups.iloc[train_idx])
    test_subjects = set(groups.iloc[test_idx])

    print("Training athletes:", len(train_subjects))
    print("Testing athletes:", len(test_subjects))

    print(
        "Overlap:",
        len(train_subjects.intersection(test_subjects))
    )

    model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    fold_accuracies.append(accuracy)

    all_actual.extend(y_test.tolist())
    all_predictions.extend(predictions.tolist())

    print("Fold accuracy:", round(accuracy * 100, 2), "%")

# Overall results

print("\n========== FIVE-FOLD RESULTS ==========")

for i, accuracy in enumerate(fold_accuracies, start=1):
    print(
        "Fold", i, ":",
        round(accuracy * 100, 2), "%"
    )

print(
    "\nMean accuracy:",
    round(sum(fold_accuracies) / len(fold_accuracies) * 100, 2),
    "%"
)

print(
    "Standard deviation:",
    round(pd.Series(fold_accuracies).std(ddof=0) * 100, 2),
    "%"
)

print("\nCombined Classification Report:")

print(
    classification_report(
        all_actual,
        all_predictions,
        zero_division=0
    )
)

print("\nCombined Confusion Matrix:")

print(
    confusion_matrix(
        all_actual,
        all_predictions,
        labels=["good", "bad"]
    )
)

print("\nFIVE-FOLD VALIDATION COMPLETED!")
