
import pandas as pd
import numpy as np
from pathlib import Path

INPUT = Path("dataset/pushup_landmarks.csv")
OUTPUT = Path("dataset/pushup_advanced_features.csv")


def point(row, index):
    return np.array([
        row[f"x_{index}"],
        row[f"y_{index}"],
        row[f"z_{index}"]
    ], dtype=float)


def angle(a, b, c):
    ba = a - b
    bc = c - b

    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)

    if denominator < 1e-8:
        return np.nan

    cosine = np.dot(ba, bc) / denominator
    cosine = np.clip(cosine, -1, 1)

    return np.degrees(np.arccos(cosine))


def distance(a, b):
    return np.linalg.norm(a - b)


def extract(row):

    # Body landmarks
    ls = point(row, 11)
    rs = point(row, 12)

    le = point(row, 13)
    re = point(row, 14)

    lw = point(row, 15)
    rw = point(row, 16)

    lh = point(row, 23)
    rh = point(row, 24)

    lk = point(row, 25)
    rk = point(row, 26)

    la = point(row, 27)
    ra = point(row, 28)

    shoulder = (ls + rs) / 2
    hip = (lh + rh) / 2
    ankle = (la + ra) / 2

    # Body scale normalization
    body_scale = distance(shoulder, ankle)

    if body_scale < 1e-8:
        return None

    # Joint angles
    features = {
        "left_elbow": angle(ls, le, lw),
        "right_elbow": angle(rs, re, rw),

        "left_shoulder": angle(le, ls, lh),
        "right_shoulder": angle(re, rs, rh),

        "left_hip": angle(ls, lh, lk),
        "right_hip": angle(rs, rh, rk),

        "left_knee": angle(lh, lk, la),
        "right_knee": angle(rh, rk, ra),

        "left_ankle": angle(lk, la, lw),
        "right_ankle": angle(rk, ra, rw),

        # Body alignment
        "body_alignment": angle(shoulder, hip, ankle),

        # Left/right symmetry
        "elbow_symmetry": abs(
            angle(ls, le, lw) - angle(rs, re, rw)
        ),

        "shoulder_symmetry": abs(
            angle(le, ls, lh) - angle(re, rs, rh)
        ),

        "hip_symmetry": abs(
            angle(ls, lh, lk) - angle(rs, rh, rk)
        ),

        # Normalized distances
        "shoulder_hip_ratio": distance(shoulder, hip) / body_scale,
        "hip_ankle_ratio": distance(hip, ankle) / body_scale,
        "shoulder_width_ratio": distance(ls, rs) / body_scale,
        "hip_width_ratio": distance(lh, rh) / body_scale
    }

    # Visibility information
    for index in [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]:
        features[f"visibility_{index}"] = row[f"visibility_{index}"]

    return features


print("Loading landmark dataset...")

df = pd.read_csv(INPUT)
df = df[df["pose_detected"] == 1].copy()

print("Extracting advanced biomechanical features...")

records = []

for _, row in df.iterrows():
    result = extract(row)

    if result is not None:
        records.append(result)

features = pd.DataFrame(records)

metadata = df[
    ["video_name", "label", "camera_angle", "frame_number"]
].reset_index(drop=True)

result = pd.concat(
    [metadata, features.reset_index(drop=True)],
    axis=1
)

result = result.replace([np.inf, -np.inf], np.nan)
result = result.dropna()

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(OUTPUT, index=False)

print("\n========== ADVANCED FEATURE REPORT ==========")
print("Total samples:", len(result))
print("Total features:", len(features.columns))
print("Saved:", OUTPUT)
print("\nADVANCED FEATURE EXTRACTION COMPLETED!")
