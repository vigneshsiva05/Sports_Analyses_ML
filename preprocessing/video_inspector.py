
import cv2
import pandas as pd
from pathlib import Path

DATASET_PATH = Path("dataset/pushups")
OUTPUT_PATH = Path("evaluation/video_report.csv")

video_extensions = {".mp4", ".mov", ".avi", ".mkv"}

results = []

for video_path in DATASET_PATH.rglob("*"):

    if video_path.suffix.lower() not in video_extensions:
        continue

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        results.append({
            "video": video_path.name,
            "category": video_path.parent.parent.name,
            "angle": video_path.parent.name,
            "status": "Failed to open"
        })
        continue

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    duration = frame_count / fps if fps > 0 else 0

    results.append({
        "video": video_path.name,
        "category": video_path.parent.parent.name,
        "angle": video_path.parent.name,
        "width": width,
        "height": height,
        "fps": round(fps, 2),
        "frames": frame_count,
        "duration_seconds": round(duration, 2),
        "status": "Success"
    })

    cap.release()

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

df = pd.DataFrame(results)
df.to_csv(OUTPUT_PATH, index=False)

print("\nVIDEO INSPECTION COMPLETED")
print("Total videos:", len(df))
print("\nVideo status:")
print(df["status"].value_counts())
print("\nReport saved:", OUTPUT_PATH)
print("\nFirst 10 videos:")
print(df.head(10).to_string(index=False))
