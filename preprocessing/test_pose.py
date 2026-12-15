
import cv2
import mediapipe as mp
from pathlib import Path

MODEL_PATH = "models/pose_landmarker_full.task"

ANGLES = ["diagonal", "front", "side"]

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
Options = mp.tasks.vision.PoseLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

for angle in ANGLES:

    folder = Path("dataset/pushups/good") / angle
    videos = list(folder.glob("*.mp4"))

    if not videos:
        print(f"\n{angle}: No videos found")
        continue

    video_path = videos[0]

    print(f"\nTesting {angle}: {video_path.name}")

    cap = cv2.VideoCapture(str(video_path))

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30

    total = 0
    detected = 0
    frame_index = 0

    options = Options(
        base_options=BaseOptions(
            model_asset_path=MODEL_PATH
        ),
        running_mode=RunningMode.VIDEO
    )

    # Fresh landmarker for each video
    with PoseLandmarker.create_from_options(options) as landmarker:

        while cap.isOpened():

            ret, frame = cap.read()

            if not ret:
                break

            if frame_index % 3 == 0:

                total += 1

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                timestamp = int(
                    frame_index * 1000 / fps
                )

                result = landmarker.detect_for_video(
                    mp_image,
                    timestamp
                )

                if result.pose_landmarks:
                    detected += 1

            frame_index += 1

    cap.release()

    rate = (
        detected / total * 100
        if total > 0 else 0
    )

    print(f"Frames sampled: {total}")
    print(f"Successful detections: {detected}")
    print(f"Failed detections: {total - detected}")
    print(f"Detection rate: {rate:.2f}%")

print("\nALL ANGLE TESTS COMPLETED")
