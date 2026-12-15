
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# Load landmark dataset
df = pd.read_csv("dataset/pushup_landmarks.csv")

# Keep detected poses only
df = df[df["pose_detected"] == 1].copy()

# Extract athlete ID
df["subject"] = df["video_name"].str.extract(
    r"(subject_\d+)"
)

# Remove rows without subject ID
df = df.dropna(subset=["subject"])

# Convert labels
df["label"] = df["label"].map({
    "good": 1,
    "bad": 0
})

# Select landmark features
feature_columns = [
    col for col in df.columns
    if col.startswith(("x_", "y_", "z_", "visibility_"))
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

train_subjects = set(groups.iloc[train_idx])
test_subjects = set(groups.iloc[test_idx])

print("\n========== SUBJECT SPLIT ==========")
print("Training subjects:", len(train_subjects))
print("Testing subjects:", len(test_subjects))
print("Overlapping subjects:", len(train_subjects & test_subjects))

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Features:", len(feature_columns))

# Save datasets
X_train.to_csv("dataset/X_train.csv", index=False)
X_test.to_csv("dataset/X_test.csv", index=False)

y_train.to_csv("dataset/y_train.csv", index=False)
y_test.to_csv("dataset/y_test.csv", index=False)

print("\nDataset preparation completed!")
