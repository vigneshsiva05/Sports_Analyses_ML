
import pandas as pd
import numpy as np
from pathlib import Path

INPUT = Path("dataset/pushup_advanced_features.csv")
OUTPUT = Path("dataset/pushup_temporal_features.csv")


def extract_video_features(group):

    group = group.sort_values("frame_number").copy()

    # Average left and right elbow angles
    group["elbow_mean"] = (
        group["left_elbow"] + group["right_elbow"]
    ) / 2

    # Average left and right shoulder angles
    group["shoulder_mean"] = (
        group["left_shoulder"] + group["right_shoulder"]
    ) / 2

    # Average left and right hip angles
    group["hip_mean"] = (
        group["left_hip"] + group["right_hip"]
    ) / 2

    # Calculate frame-to-frame elbow movement
    group["elbow_change"] = group["elbow_mean"].diff().abs()

    features = {}

    # Elbow movement
    for column in [
        "elbow_mean",
        "shoulder_mean",
        "hip_mean",
        "body_alignment_error"
    ]:
        features[f"{column}_mean"] = group[column].mean()
        features[f"{column}_std"] = group[column].std()
        features[f"{column}_min"] = group[column].min()
        features[f"{column}_max"] = group[column].max()

    # Elbow range
    features["elbow_range"] = (
        group["elbow_mean"].max() -
        group["elbow_mean"].min()
    )

    # Movement speed proxy
    features["elbow_change_mean"] = (
        group["elbow_change"].mean()
    )

    features["elbow_change_std"] = (
        group["elbow_change"].std()
    )

    # Symmetry
    features["elbow_symmetry_mean"] = (
        group["elbow_symmetry"].mean()
    )

    features["hip_symmetry_mean"] = (
        group["hip_symmetry"].mean()
    )

    # Video metadata
    features["frame_count"] = len(group)
    features["camera_angle"] = group["camera_angle"].mode().iloc[0]

    return pd.Series(features)


print("Loading advanced feature dataset...")

df = pd.read_csv(INPUT)

print("Total frames:", len(df))
print("Total videos:", df["video_name"].nunique())

print("\nExtracting video-level temporal features...")

records = []

for video_name, group in df.groupby("video_name"):

    features = extract_video_features(group)

    records.append({
        "video_name": video_name,
        "label": group["label"].iloc[0],
        **features.to_dict()
    })

result = pd.DataFrame(records)

result = result.replace([np.inf, -np.inf], np.nan)
result = result.dropna()

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(OUTPUT, index=False)

print("\n========== TEMPORAL FEATURE REPORT ==========")

print("Total videos:", len(result))
print("Total features:", len(result.columns) - 2)

print("\nLabels:")
print(result["label"].value_counts())

print("\nCamera angles:")
print(result["camera_angle"].value_counts())

print("\nSaved:", OUTPUT)

print("\nTEMPORAL FEATURE EXTRACTION COMPLETED!")
