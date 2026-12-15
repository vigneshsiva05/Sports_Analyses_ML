
import pandas as pd

from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv("dataset/pushup_advanced_features.csv")

metadata = [
    "video_name",
    "label",
    "camera_angle",
    "frame_number"
]

X = df.drop(columns=metadata)
y = df["label"]
groups = df["video_name"]

# Same video-based split for both experiments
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

# Experiment A: All features
feature_sets = {
    "ALL FEATURES": list(X.columns),

    "WITHOUT VISIBILITY": [
        col for col in X.columns
        if not col.startswith("visibility_")
    ]
}

results = {}

for experiment, columns in feature_sets.items():

    print("\n================================")
    print(experiment)
    print("================================")

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

    model.fit(
        X_train[columns],
        y_train
    )

    predictions = model.predict(
        X_test[columns]
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    results[experiment] = accuracy

    print("Number of features:", len(columns))

    print(
        "Accuracy:",
        round(accuracy * 100, 2),
        "%"
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

# Final comparison
print("\n========== FINAL COMPARISON ==========")

for name, accuracy in results.items():
    print(name, ":", round(accuracy * 100, 2), "%")
