from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import math
from pathlib import Path
import cv2
import mediapipe as mp

DATASET_PATH = Path("dataset/squats")
MODEL_PATH = Path("models/pose_landmarker_full.task")
OUTPUT_PATH = Path("dataset/squat_world_landmarks.csv")
FRAME_INTERVAL = 3

# Exact duplicate / conflicting-label videos found during MD5 audit:
# - subject_006_squat_{bad,good}_side.mp4 == subject_005_squat_{bad,good}_side.mp4
# - subject_003_squat_{good,bad}_diagonal.mp4 are identical files with conflicting labels
# - subject_015_squat_good_side.mp4 == subject_026_squat_bad_side.mp4 (conflicting labels)
# - subject_023_squat_{good,bad}_side.mp4 are identical files with conflicting labels
DROP_VIDEOS = {
    "subject_006_squat_bad_side.mp4",
    "subject_006_squat_good_side.mp4",
    "subject_003_squat_good_diagonal.mp4",
    "subject_003_squat_bad_diagonal.mp4",
    "subject_015_squat_good_side.mp4",
    "subject_026_squat_bad_side.mp4",
    "subject_023_squat_good_side.mp4",
    "subject_023_squat_bad_side.mp4",
}


def build_columns():
    cols = [
        "video_name",
        "label",
        "camera_angle",
        "width",
        "height",
        "fps",
        "frame_number",
        "timestamp_ms",
        "pose_detected",
    ]
    for i in range(33):
        cols.extend([f"x_{i}", f"y_{i}", f"z_{i}", f"visibility_{i}"])
    for i in range(33):
        cols.extend([f"wx_{i}", f"wy_{i}", f"wz_{i}"])
    return cols


def process_video(video_path_str: str):
    video_path = Path(video_path_str)
    label = video_path.parent.parent.name
    angle = video_path.parent.name

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return video_path.name, []

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0

    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
    )

    rows = []
    frame_number = 0
    last_ts = -1

    try:
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_number % FRAME_INTERVAL == 0:
                    ts = max(last_ts + 1, int(frame_number * 1000 / fps))
                    last_ts = ts
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    res = landmarker.detect_for_video(mp_img, ts)

                    if res.pose_landmarks and res.pose_world_landmarks:
                        row = {
                            "video_name": video_path.name,
                            "label": label,
                            "camera_angle": angle,
                            "width": width,
                            "height": height,
                            "fps": fps,
                            "frame_number": frame_number,
                            "timestamp_ms": ts,
                            "pose_detected": 1,
                        }
                        for i, lm in enumerate(res.pose_landmarks[0]):
                            row[f"x_{i}"] = lm.x
                            row[f"y_{i}"] = lm.y
                            row[f"z_{i}"] = lm.z
                            row[f"visibility_{i}"] = lm.visibility
                        for i, wlm in enumerate(res.pose_world_landmarks[0]):
                            row[f"wx_{i}"] = wlm.x
                            row[f"wy_{i}"] = wlm.y
                            row[f"wz_{i}"] = wlm.z
                        rows.append(row)

                frame_number += 1
    finally:
        cap.release()

    return video_path.name, rows


def main():
    videos = sorted(
        p for p in DATASET_PATH.rglob("*")
        if p.is_file()
        and p.suffix.lower() in {".mp4", ".avi", ".mov", ".webm"}
        and p.name not in DROP_VIDEOS
    )
    print(f"Found {len(videos)} clean squat videos (excluded {len(DROP_VIDEOS)} duplicate/conflicting files).")

    cols = build_columns()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    all_rows = []
    done = 0
    with ProcessPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(process_video, str(v)): v.name for v in videos}
        for fut in as_completed(futures):
            _, rows = fut.result()
            all_rows.extend(rows)
            done += 1
            if done % 20 == 0 or done == len(videos):
                print(f"Progress: {done}/{len(videos)} videos ({len(all_rows)} frames)")

    all_rows.sort(key=lambda r: (r["video_name"], r["frame_number"]))

    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"Saved {len(all_rows)} pose frames across {len(videos)} videos to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
