
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

df = pd.read_csv("dataset/pushup_features.csv")

# Extract athlete ID
df["subject"] = df["video_name"].str.extract(
    r"(subject_\d+)"
)

# Convert labels
df["label"] = df["label"].map({
    "good": 1,
    "bad": 0
})

# Select numerical features
feature_columns = [
    "left_elbow_angle",
    "right_elbow_angle",
    "shoulder_angle",
    "hip_angle",
    "body_alignment",
    "shoulder_hip_distance",
    "hip_ankle_distance"
]

X = df[feature_columns]
y = df["label"]
groups = df["subject"]

# Split by athlete
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

print("\n========== FEATURE DATASET ==========")
print("Training subjects:", groups.iloc[train_idx].nunique())
print("Testing subjects:", groups.iloc[test_idx].nunique())
print("Overlapping subjects:", len(
    set(groups.iloc[train_idx]) &
    set(groups.iloc[test_idx])
))

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Features:", len(feature_columns))

# Save
X_train.to_csv("dataset/X_feature_train.csv", index=False)
X_test.to_csv("dataset/X_feature_test.csv", index=False)

y_train.to_csv("dataset/y_feature_train.csv", index=False)
y_test.to_csv("dataset/y_feature_test.csv", index=False)

print("\nFEATURE DATASET PREPARED!")
