
import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("dataset/pushup_advanced_features.csv")

# Select numerical features only
metadata = [
    "video_name",
    "label",
    "camera_angle",
    "frame_number"
]

features = df.drop(columns=metadata)

# =====================================
# COMPARE GOOD AND BAD
# =====================================

good = df[df["label"] == "good"][features.columns]
bad = df[df["label"] == "bad"][features.columns]

results = []

for column in features.columns:

    good_mean = good[column].mean()
    bad_mean = bad[column].mean()

    good_std = good[column].std()
    bad_std = bad[column].std()

    pooled_std = np.sqrt(
        (good_std ** 2 + bad_std ** 2) / 2
    )

    difference = (
        abs(good_mean - bad_mean) / pooled_std
        if pooled_std > 1e-10 else 0
    )

    results.append({
        "feature": column,
        "good_mean": good_mean,
        "bad_mean": bad_mean,
        "difference": difference
    })

report = pd.DataFrame(results)

report = report.sort_values(
    "difference",
    ascending=False
)

print("\n========== FEATURE DIFFERENCE REPORT ==========")

print(report.to_string(index=False, float_format="%.4f"))

# =====================================
# CAMERA ANGLE COMPARISON
# =====================================

print("\n========== CAMERA ANGLE FEATURE COMPARISON ==========")

for camera in df["camera_angle"].unique():

    subset = df[df["camera_angle"] == camera]

    print("\nCAMERA:", camera)

    print(
        subset.groupby("label")[
            ["left_elbow", "right_elbow",
             "body_alignment_error",
             "left_shoulder", "right_shoulder"]
        ].mean().round(2)
    )

print("\nFEATURE ANALYSIS COMPLETED!")
