import math
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2
import joblib
import mediapipe as mp
import pandas as pd

from preprocessing.biomechanical_features import aggregate_video_features, compute_frame_features
from preprocessing.rep_counter import evaluate_reps, evaluate_squat_reps
from preprocessing.scoring import compute_performance_scores
from preprocessing.squat_features import aggregate_squat_features, compute_squat_frame_features

POSE_MODEL_PATH = ROOT_DIR / "models" / "pose_landmarker_full.task"
PUSHUP_MODEL_PATH = ROOT_DIR / "models" / "pushup_model" / "pushup_world_ensemble.pkl"
SQUAT_MODEL_PATH = ROOT_DIR / "models" / "squat_model" / "squat_world_ensemble.pkl"


class ExerciseAnalyzer:
    """Extracts 3D MediaPipe world landmarks and classifies push-up or squat form + reps."""

    def __init__(self, exercise: str = "pushup", pose_model_path: Path = POSE_MODEL_PATH):
        self.exercise = exercise.lower()
        model_path = SQUAT_MODEL_PATH if self.exercise == "squat" else PUSHUP_MODEL_PATH
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.feature_columns = bundle["feature_columns"]
        self.pose_model_path = pose_model_path

    def _extract_landmarks(self, video_path: Path) -> tuple[pd.DataFrame, dict]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("Could not open uploaded video file.")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Match ~5 sampled frames/sec from training (15 fps with interval 3)
        frame_step = max(1, round(fps / 5.0))

        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(self.pose_model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
        )

        rows = []
        frame_number = 0
        sampled_frames = 0
        last_ts = -1

        try:
            with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    if frame_number % frame_step == 0:
                        sampled_frames += 1
                        ts = max(last_ts + 1, int(frame_number * 1000 / fps))
                        last_ts = ts
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                        res = landmarker.detect_for_video(mp_img, ts)

                        if res.pose_landmarks and res.pose_world_landmarks:
                            row = {
                                "video_name": video_path.name,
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

        duration_s = round(frame_number / fps, 2) if fps > 0 else 0.0
        meta = {
            "width": width,
            "height": height,
            "fps": round(fps, 2),
            "total_frames": frame_number or total_frames,
            "sampled_frames": sampled_frames,
            "pose_frames": len(rows),
            "duration_s": duration_s,
        }
        return pd.DataFrame(rows), meta

    def analyze(self, video_path: Path) -> dict:
        lm_df, video_info = self._extract_landmarks(video_path)
        if len(lm_df) < 5:
            raise ValueError(
                f"Only {len(lm_df)} pose frames detected. Ensure the athlete's full body is visible."
            )

        if self.exercise == "squat":
            return self._analyze_squat(lm_df, video_info)
        return self._analyze_pushup(lm_df, video_info)

    def _analyze_pushup(self, lm_df: pd.DataFrame, video_info: dict) -> dict:
        framed = compute_frame_features(lm_df)
        feats = aggregate_video_features(framed)
        X = pd.DataFrame([{col: feats.get(col) for col in self.feature_columns}])

        probs = self.model.predict_proba(X)[0]
        bad_prob, good_prob = float(probs[0]), float(probs[1])
        pred_label = "good" if good_prob >= 0.5 else "bad"
        confidence = max(good_prob, bad_prob) * 100.0

        counts, reps = evaluate_reps(framed, self.model, self.feature_columns, video_info["duration_s"])
        scores = compute_performance_scores(good_prob * 100.0, counts, reps)

        metrics = {
            "elbow_bottom_deg": round(float(feats["bot_w_elbow"]), 1),
            "elbow_range_deg": round(float(feats["rep_depth_w_elbow"]), 1),
            "shoulder_angle_deg": round(float(feats["w_shoulder_p50"]), 1),
            "alignment_error_deg": round(float(feats["w_align_err_p50"]), 1),
            "shoulder_drop_cm": round(float(feats["sh_drop_range_m"]) * 100.0, 1),
            "elbow_speed_deg_s": round(float(feats["w_elbow_vel_mean"]), 1),
        }
        display_metrics = [
            ["Bottom Elbow Angle", f"{metrics['elbow_bottom_deg']}°"],
            ["Elbow Range", f"{metrics['elbow_range_deg']}°"],
            ["Shoulder Angle", f"{metrics['shoulder_angle_deg']}°"],
            ["Alignment Error", f"{metrics['alignment_error_deg']}°"],
            ["Shoulder Drop", f"{metrics['shoulder_drop_cm']} cm"],
            ["Elbow Speed", f"{metrics['elbow_speed_deg_s']} °/s"],
        ]

        feedback = []
        if metrics["shoulder_angle_deg"] > 65.0:
            feedback.append(f"Elbows flared out (median shoulder angle {metrics['shoulder_angle_deg']}°; aim for ~45°–60°).")
        else:
            feedback.append(f"Controlled shoulder/elbow tuck ({metrics['shoulder_angle_deg']}°).")
        if metrics["alignment_error_deg"] > 18.0:
            feedback.append(f"Body alignment deviated ({metrics['alignment_error_deg']}° plank error); keep core tight.")
        else:
            feedback.append(f"Solid plank alignment ({metrics['alignment_error_deg']}° median deviation).")
        if metrics["elbow_bottom_deg"] > 100.0:
            feedback.append(f"Shallow bottom depth (elbow {metrics['elbow_bottom_deg']}°; try lowering closer to ≤90°).")
        else:
            feedback.append(f"Good push-up depth (bottom elbow {metrics['elbow_bottom_deg']}°).")

        return {
            "exercise": "pushup",
            "prediction": pred_label,
            "confidence_pct": round(confidence, 1),
            "probabilities": {"good": round(good_prob * 100.0, 1), "bad": round(bad_prob * 100.0, 1)},
            "counts": counts,
            "scores": scores,
            "reps": reps,
            "video_info": video_info,
            "metrics": metrics,
            "display_metrics": display_metrics,
            "feedback": feedback,
        }

    def _analyze_squat(self, lm_df: pd.DataFrame, video_info: dict) -> dict:
        framed = compute_squat_frame_features(lm_df)
        feats = aggregate_squat_features(framed)
        X = pd.DataFrame([{col: feats.get(col) for col in self.feature_columns}])

        probs = self.model.predict_proba(X)[0]
        bad_prob, good_prob = float(probs[0]), float(probs[1])
        pred_label = "good" if good_prob >= 0.5 else "bad"
        confidence = max(good_prob, bad_prob) * 100.0

        counts, reps = evaluate_squat_reps(framed, self.model, self.feature_columns, video_info["duration_s"])
        scores = compute_performance_scores(good_prob * 100.0, counts, reps)

        metrics = {
            "knee_bottom_deg": round(float(feats["bot_w_knee"]), 1),
            "knee_range_deg": round(float(feats["rep_depth_w_knee"]), 1),
            "knee_hip_ratio": round(float(feats["w_knee_hip_ratio_p50"]), 2),
            "torso_lean_deg": round(float(feats["bot_w_torso_lean"]), 1),
            "hip_drop_cm": round(float(feats["hip_drop_range_m"]) * 100.0, 1),
            "knee_speed_deg_s": round(float(feats["w_knee_vel_mean"]), 1),
        }
        display_metrics = [
            ["Bottom Knee Angle", f"{metrics['knee_bottom_deg']}°"],
            ["Knee Range", f"{metrics['knee_range_deg']}°"],
            ["Knee / Hip Ratio", f"{metrics['knee_hip_ratio']}"],
            ["Torso Lean (Bottom)", f"{metrics['torso_lean_deg']}°"],
            ["Hip Drop", f"{metrics['hip_drop_cm']} cm"],
            ["Knee Speed", f"{metrics['knee_speed_deg_s']} °/s"],
        ]

        feedback = []
        if metrics["knee_bottom_deg"] > 110.0:
            feedback.append(f"Shallow squat depth (bottom knee angle {metrics['knee_bottom_deg']}°; aim closer to ≤95°).")
        else:
            feedback.append(f"Good squat depth (bottom knee angle {metrics['knee_bottom_deg']}°).")
        if metrics["knee_hip_ratio"] < 1.30:
            feedback.append(f"Knees tracked narrow/inward (knee-to-hip ratio {metrics['knee_hip_ratio']}); push knees out.")
        else:
            feedback.append(f"Good knee tracking width (ratio {metrics['knee_hip_ratio']}).")
        if metrics["torso_lean_deg"] > 45.0:
            feedback.append(f"Excessive forward torso lean at bottom ({metrics['torso_lean_deg']}°); keep chest up.")
        else:
            feedback.append(f"Balanced torso angle ({metrics['torso_lean_deg']}°).")

        return {
            "exercise": "squat",
            "prediction": pred_label,
            "confidence_pct": round(confidence, 1),
            "probabilities": {"good": round(good_prob * 100.0, 1), "bad": round(bad_prob * 100.0, 1)},
            "counts": counts,
            "scores": scores,
            "reps": reps,
            "video_info": video_info,
            "metrics": metrics,
            "display_metrics": display_metrics,
            "feedback": feedback,
        }


PushupAnalyzer = ExerciseAnalyzer
