
import pandas as pd

df = pd.read_csv("dataset/pushup_landmarks.csv")

# Keep detected poses
df = df[df["pose_detected"] == 1].copy()

# Summarize each video
summary = df.groupby(
    ["video_name", "label", "camera_angle"]
).agg(
    frames=("frame_number", "count")
).reset_index()

print("\n========== VIDEO SUMMARY ==========")
print("Total videos:", len(summary))
print("\nVideos by label:")
print(summary["label"].value_counts())

print("\nVideos by camera angle:")
print(pd.crosstab(summary["camera_angle"], summary["label"]))

# Extract athlete/subject ID from filename
summary["subject"] = summary["video_name"].str.extract(
    r"(subject_\d+)"
)

print("\n========== SUBJECT CHECK ==========")
print("Unique subjects:", summary["subject"].nunique())
print("Videos per subject:")
print(summary.groupby("subject").size().describe())

print("\n========== FRAME COUNTS ==========")
print(summary["frames"].describe())

print("\nCHECK COMPLETED")
