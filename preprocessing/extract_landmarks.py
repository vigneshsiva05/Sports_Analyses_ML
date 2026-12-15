
import cv2
import csv
import mediapipe as mp
import math

from pathlib import Path

# -------------------------------
# CONFIGURATION
# -------------------------------

DATASET_PATH = Path("dataset/pushups")
MODEL_PATH = Path("models/pose_landmarker_full.task")

OUTPUT_PATH = Path("dataset/pushup_landmarks.csv")

FRAME_INTERVAL = 3

# -------------------------------
# MEDIAPIPE SETUP
# -------------------------------

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
Options = mp.tasks.vision.PoseLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

# -------------------------------
# CSV COLUMNS
# -------------------------------

columns = [
    "video_name",
    "label",
    "camera_angle",
    "frame_number",
    "timestamp_ms",
    "pose_detected"
]

for i in range(33):
    columns.extend([
        f"x_{i}",
        f"y_{i}",
        f"z_{i}",
        f"visibility_{i}"
    ])

# -------------------------------
# FIND ALL VIDEOS
# -------------------------------

videos = sorted(
    p for p in DATASET_PATH.rglob("*")
    if p.is_file()
    and p.suffix.lower() in [".mp4", ".avi", ".mov"]
)

print("Total videos found:", len(videos))

if len(videos) == 0:
    raise FileNotFoundError("No videos found!")

# -------------------------------
# EXTRACT LANDMARKS
# -------------------------------

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

total_frames = 0
successful_frames = 0
failed_frames = 0
processed_videos = 0

with open(
    OUTPUT_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as csvfile:

    writer = csv.DictWriter(
        csvfile,
        fieldnames=columns
    )

    writer.writeheader()

    for video_number, video_path in enumerate(videos, 1):

        label = video_path.parent.parent.name
        angle = video_path.parent.name

        print(
            f"\n[{video_number}/{len(videos)}] "
            f"Processing: {video_path.name}"
        )

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            print("Could not open video. Skipping.")
            continue

        fps = cap.get(cv2.CAP_PROP_FPS)

        if not math.isfinite(fps) or fps <= 0:
            fps = 30.0

        frame_number = 0
        last_timestamp = -1

        options = Options(
            base_options=BaseOptions(
                model_asset_path=str(MODEL_PATH)
            ),
            running_mode=RunningMode.VIDEO
        )

        try:
            with PoseLandmarker.create_from_options(
                options
            ) as landmarker:

                while True:

                    ret, frame = cap.read()

                    if not ret:
                        break

                    if frame_number % FRAME_INTERVAL == 0:

                        total_frames += 1

                        timestamp = max(
                            last_timestamp + 1,
                            int(frame_number * 1000 / fps)
                        )

                        last_timestamp = timestamp

                        rgb = cv2.cvtColor(
                            frame,
                            cv2.COLOR_BGR2RGB
                        )

                        mp_image = mp.Image(
                            image_format=mp.ImageFormat.SRGB,
                            data=rgb
                        )

                        result = landmarker.detect_for_video(
                            mp_image,
                            timestamp
                        )

                        row = {
                            "video_name": video_path.name,
                            "label": label,
                            "camera_angle": angle,
                            "frame_number": frame_number,
                            "timestamp_ms": timestamp,
                            "pose_detected": 0
                        }

                        # Store all 33 landmarks
                        if result.pose_landmarks:

                            landmarks = result.pose_landmarks[0]

                            row["pose_detected"] = 1

                            successful_frames += 1

                            for i, landmark in enumerate(landmarks):

                                row[f"x_{i}"] = landmark.x
                                row[f"y_{i}"] = landmark.y
                                row[f"z_{i}"] = landmark.z
                                row[f"visibility_{i}"] = (
                                    landmark.visibility
                                )

                        else:
                            failed_frames += 1

                            for i in range(33):
                                row[f"x_{i}"] = ""
                                row[f"y_{i}"] = ""
                                row[f"z_{i}"] = ""
                                row[f"visibility_{i}"] = ""

                        writer.writerow(row)

                    frame_number += 1

            processed_videos += 1

        except Exception as error:
            print("Video processing error:", error)

        finally:
            cap.release()

        print(
            f"Frames processed: {frame_number}"
        )

# -------------------------------
# FINAL REPORT
# -------------------------------

print("\n========== EXTRACTION REPORT ==========")

print("Videos found:", len(videos))
print("Videos completed:", processed_videos)

print("Total sampled frames:", total_frames)
print("Successful pose detections:", successful_frames)
print("Failed pose detections:", failed_frames)

if total_frames:
    rate = successful_frames / total_frames * 100
    print(f"Detection rate: {rate:.2f}%")

print("\nCSV saved at:", OUTPUT_PATH)

print("\nLANDMARK EXTRACTION COMPLETED")
