
import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# FILE PATHS
# ==========================================

INPUT = Path("dataset/pushup_landmarks.csv")
OUTPUT = Path("dataset/pushup_advanced_features.csv")


# ==========================================
# LANDMARK FUNCTIONS
# ==========================================

def point(row, index):
    return np.array([
        row[f"x_{index}"],
        row[f"y_{index}"],
        row[f"z_{index}"]
    ], dtype=float)


def angle(a, b, c):
    """
    Calculate the angle ABC in degrees.
    """

    ba = a - b
    bc = c - b

    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)

    if denominator < 1e-8:
        return np.nan

    cosine = np.dot(ba, bc) / denominator
    cosine = np.clip(cosine, -1.0, 1.0)

    return np.degrees(np.arccos(cosine))


def distance(a, b):
    return np.linalg.norm(a - b)


# ==========================================
# ADVANCED FEATURE EXTRACTION
# ==========================================

def extract(row):

    # MediaPipe pose landmarks
    ls = point(row, 11)  # Left shoulder
    rs = point(row, 12)  # Right shoulder

    le = point(row, 13)  # Left elbow
    re = point(row, 14)  # Right elbow

    lw = point(row, 15)  # Left wrist
    rw = point(row, 16)  # Right wrist

    lh = point(row, 23)  # Left hip
    rh = point(row, 24)  # Right hip

    lk = point(row, 25)  # Left knee
    rk = point(row, 26)  # Right knee

    la = point(row, 27)  # Left ankle
    ra = point(row, 28)  # Right ankle

    # Average body points
    shoulder = (ls + rs) / 2
    hip = (lh + rh) / 2
    ankle = (la + ra) / 2

    # Body scale
    body_scale = distance(shoulder, ankle)

    if body_scale < 1e-8:
        return None

    # ======================================
    # JOINT ANGLES
    # ======================================

    left_elbow = angle(ls, le, lw)
    right_elbow = angle(rs, re, rw)

    left_shoulder = angle(le, ls, lh)
    right_shoulder = angle(re, rs, rh)

    left_hip = angle(ls, lh, lk)
    right_hip = angle(rs, rh, rk)

    left_knee = angle(lh, lk, la)
    right_knee = angle(rh, rk, ra)

    # ======================================
    # BODY ALIGNMENT
    # ======================================

    hip_angle = angle(shoulder, hip, ankle)

    # Deviation from a straight shoulder-hip-ankle line.
    body_alignment_error = 180 - hip_angle

    # ======================================
    # SYMMETRY FEATURES
    # ======================================

    elbow_symmetry = abs(left_elbow - right_elbow)

    shoulder_symmetry = abs(
        left_shoulder - right_shoulder
    )

    hip_symmetry = abs(left_hip - right_hip)

    # ======================================
    # DISTANCE FEATURES
    # ======================================

    shoulder_hip_ratio = (
        distance(shoulder, hip) / body_scale
    )

    hip_ankle_ratio = (
        distance(hip, ankle) / body_scale
    )

    shoulder_width_ratio = (
        distance(ls, rs) / body_scale
    )

    hip_width_ratio = (
        distance(lh, rh) / body_scale
    )

    # ======================================
    # FEATURE DICTIONARY
    # ======================================

    features = {

        "left_elbow": left_elbow,
        "right_elbow": right_elbow,

        "left_shoulder": left_shoulder,
        "right_shoulder": right_shoulder,

        "left_hip": left_hip,
        "right_hip": right_hip,

        "left_knee": left_knee,
        "right_knee": right_knee,

        "body_alignment_error": body_alignment_error,

        "elbow_symmetry": elbow_symmetry,
        "shoulder_symmetry": shoulder_symmetry,
        "hip_symmetry": hip_symmetry,

        "shoulder_hip_ratio": shoulder_hip_ratio,
        "hip_ankle_ratio": hip_ankle_ratio,

        "shoulder_width_ratio": shoulder_width_ratio,
        "hip_width_ratio": hip_width_ratio
    }

    # ======================================
    # LANDMARK VISIBILITY
    # ======================================

    landmark_indices = [
        11, 12, 13, 14, 15, 16,
        23, 24, 25, 26, 27, 28
    ]

    for index in landmark_indices:

        features[f"visibility_{index}"] = float(
            row[f"visibility_{index}"]
        )

    return features


# ==========================================
# MAIN PROGRAM
# ==========================================

print("Loading landmark dataset...")

if not INPUT.exists():
    raise FileNotFoundError(
        f"Landmark dataset not found: {INPUT}"
    )

df = pd.read_csv(INPUT)

print("Original samples:", len(df))

# Keep only detected poses
df = df[df["pose_detected"] == 1].copy()

print("Valid pose samples:", len(df))

print("\nExtracting advanced features...")

records = []

for _, row in df.iterrows():

    extracted = extract(row)

    if extracted is not None:

        records.append({

            "video_name": row["video_name"],
            "label": row["label"],
            "camera_angle": row["camera_angle"],
            "frame_number": row["frame_number"],

            **extracted
        })


# ==========================================
# CLEAN DATA
# ==========================================

result = pd.DataFrame(records)

result = result.replace(
    [np.inf, -np.inf],
    np.nan
)

result = result.dropna()

# Create output directory
OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

# Save CSV
result.to_csv(
    OUTPUT,
    index=False
)


# ==========================================
# REPORT
# ==========================================

print("\n========== ADVANCED FEATURE REPORT ==========")

print("Total samples:", len(result))

print("Total features:", len(result.columns) - 4)

print("Total videos:", result["video_name"].nunique())

print("\nLabel distribution:")
print(result["label"].value_counts())

print("\nCamera angle distribution:")
print(result["camera_angle"].value_counts())

print("\nBody alignment error statistics:")
print(result["body_alignment_error"].describe().round(3))

print("\nMissing values:", result.isnull().sum().sum())

print("\nSaved:", OUTPUT)

print("\nADVANCED FEATURE EXTRACTION COMPLETED!")
