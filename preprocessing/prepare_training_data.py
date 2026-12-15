
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# ==========================================
# FILE PATHS
# ==========================================

INPUT = Path("dataset/pushup_advanced_features.csv")
OUTPUT = Path("dataset")

# ==========================================
# LOAD DATASET
# ==========================================

print("Loading advanced feature dataset...")

df = pd.read_csv(INPUT)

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

# ==========================================
# CLEAN DATA
# ==========================================

print("Cleaning dataset...")

df = df.replace([float("inf"), float("-inf")], pd.NA)

df = df.dropna(
    subset=feature_columns + ["label", "video_name"]
)

df = df[df["label"].isin(["good", "bad"])].copy()

# Keep original values; do not remove outliers blindly.
X = df[feature_columns]
y = df["label"]

groups = df["video_name"]


# ==========================================
# SPLIT BY SUBJECT (ATHLETE)
# ==========================================

print("Splitting athletes into training and testing...")

from sklearn.model_selection import GroupShuffleSplit

# Extract athlete ID from video name
df["subject"] = df["video_name"].str.extract(
    r"^(subject_\d+)"
)

# Check missing subject IDs
if df["subject"].isna().any():
    raise ValueError("Some video names do not contain subject IDs!")

# Get unique athletes
unique_subjects = df["subject"].unique()

print("Total athletes:", len(unique_subjects))

# Split athletes without overlap
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=df["subject"])
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

# Get corresponding videos
train_videos = df.iloc[train_idx]
test_videos = df.iloc[test_idx]

# Verify athlete separation
overlap = set(train_videos["subject"]) & set(test_videos["subject"])

print("Subject overlap:", len(overlap))

if overlap:
    raise ValueError("Athlete overlap detected!")


# ==========================================
# SAVE DATASETS
# ==========================================

train_data = X_train.copy()
train_data["label"] = y_train
train_data["video_name"] = groups.iloc[train_idx]

test_data = X_test.copy()
test_data["label"] = y_test
test_data["video_name"] = groups.iloc[test_idx]

train_data.to_csv(
    OUTPUT / "pushup_train.csv",
    index=False
)

test_data.to_csv(
    OUTPUT / "pushup_test.csv",
    index=False
)

# ==========================================
# SUMMARY
# ==========================================

print("\n========== DATASET SUMMARY ==========")

print("Total frames:", len(df))
print("Total videos:", df["video_name"].nunique())

print("\nTraining frames:", len(X_train))
print("Testing frames:", len(X_test))

print("\nTraining videos:", train_videos["video_name"].nunique())
print("Testing videos:", test_videos["video_name"].nunique())

print("\nTraining labels:")
print(y_train.value_counts())

print("\nTesting labels:")
print(y_test.value_counts())

print("\nFeature count:", len(feature_columns))

print("\nTraining and testing datasets saved successfully!")
