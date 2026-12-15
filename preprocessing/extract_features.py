
import pandas as pd
import numpy as np

from pathlib import Path

INPUT = Path("dataset/pushup_landmarks.csv")
OUTPUT = Path("dataset/pushup_features.csv")


def get_point(row, index):
    return np.array([
        row[f"x_{index}"],
        row[f"y_{index}"],
        row[f"z_{index}"]
    ], dtype=float)


def calculate_angle(a, b, c):
    ba = a - b
    bc = c - b

    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)

    if denominator == 0:
        return np.nan

    cosine = np.dot(ba, bc) / denominator
    cosine = np.clip(cosine, -1.0, 1.0)

    return np.degrees(np.arccos(cosine))


def calculate_features(row):

    # MediaPipe landmark indexes
    left_shoulder = get_point(row, 11)
    right_shoulder = get_point(row, 12)

    left_elbow = get_point(row, 13)
    right_elbow = get_point(row, 14)

    left_wrist = get_point(row, 15)
    right_wrist = get_point(row, 16)

    left_hip = get_point(row, 23)
    right_hip = get_point(row, 24)

    left_ankle = get_point(row, 27)
    right_ankle = get_point(row, 28)

    # Average body points
    shoulder = (left_shoulder + right_shoulder) / 2
    hip = (left_hip + right_hip) / 2
    ankle = (left_ankle + right_ankle) / 2

    elbow_angle_left = calculate_angle(
        left_shoulder, left_elbow, left_wrist
    )

    elbow_angle_right = calculate_angle(
        right_shoulder, right_elbow, right_wrist
    )

    shoulder_angle = calculate_angle(
        left_elbow, left_shoulder, left_hip
    )

    hip_angle = calculate_angle(
        shoulder, hip, ankle
    )

    body_alignment = calculate_angle(
        shoulder, hip, ankle
    )

    return {
        "left_elbow_angle": elbow_angle_left,
        "right_elbow_angle": elbow_angle_right,
        "shoulder_angle": shoulder_angle,
        "hip_angle": hip_angle,
        "body_alignment": body_alignment,
        "shoulder_hip_distance": np.linalg.norm(
            shoulder - hip
        ),
        "hip_ankle_distance": np.linalg.norm(
            hip - ankle
        )
    }


print("Loading landmark dataset...")

df = pd.read_csv(INPUT)

# Keep detected poses only
df = df[df["pose_detected"] == 1].copy()

print("Extracting biomechanical features...")

features = pd.DataFrame(
    [calculate_features(row) for _, row in df.iterrows()]
)

# Keep video information and labels
result = pd.concat([
    df[["video_name", "label", "camera_angle"]],
    features
], axis=1)

result = result.replace([np.inf, -np.inf], np.nan)
result = result.dropna()

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

result.to_csv(OUTPUT, index=False)

print("\n========== FEATURE REPORT ==========")
print("Total samples:", len(result))
print("Features:", len(features.columns))
print("Saved:", OUTPUT)
print("\nFEATURE EXTRACTION COMPLETED!")
