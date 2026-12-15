from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# ==========================================
# FILE PATHS
# ==========================================
TEST_PATH = Path("dataset/pushup_test.csv")
MODEL_PATH = Path("models/pushup_xgboost.pkl")

# ==========================================
# LOAD DATA AND MODEL
# ==========================================
test_df = pd.read_csv(TEST_PATH)
model = joblib.load(MODEL_PATH)

feature_columns = [c for c in test_df.columns if c not in ("label", "video_name")]

X_test = test_df[feature_columns]
test_df["actual_num"] = (test_df["label"] == "good").astype(int)
test_df["pred_prob_good"] = model.predict_proba(X_test)[:, 1]
test_df["pred_num"] = (test_df["pred_prob_good"] >= 0.5).astype(int)

# ==========================================
# AGGREGATE BY VIDEO
# ==========================================
video_summary = (
    test_df.groupby("video_name", as_index=False)
    .agg(
        actual_label=("label", "first"),
        actual_num=("actual_num", "first"),
        frames=("pred_num", "count"),
        mean_prob_good=("pred_prob_good", "mean"),
        good_frame_ratio=("pred_num", "mean"),
    )
)

video_summary["pred_by_prob"] = (video_summary["mean_prob_good"] >= 0.5).astype(int)
video_summary["pred_by_vote"] = (video_summary["good_frame_ratio"] >= 0.5).astype(int)
video_summary["angle"] = video_summary["video_name"].str.extract(r"_(front|side|diagonal)\.mp4$")[0].fillna("unknown")


def print_metrics(title: str, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    print(f"\n========== {title} ==========")
    print(f"Videos   : {len(y_true)}")
    print(f"Accuracy : {acc:.4f} ({acc * 100:.2f}%)")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    print("Confusion Matrix (rows=actual [bad, good], cols=pred [bad, good]):")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=["bad", "good"], zero_division=0))


print_metrics(
    "VIDEO-LEVEL (MEAN PROBABILITY >= 0.5)",
    video_summary["actual_num"],
    video_summary["pred_by_prob"],
)

print_metrics(
    "VIDEO-LEVEL (MAJORITY VOTE >= 0.5)",
    video_summary["actual_num"],
    video_summary["pred_by_vote"],
)

print("\n========== ACCURACY BY CAMERA ANGLE (MEAN PROB) ==========")
for angle, group in video_summary.groupby("angle"):
    acc = accuracy_score(group["actual_num"], group["pred_by_prob"])
    print(f"{angle:10s}: {int((group['actual_num'] == group['pred_by_prob']).sum())}/{len(group)} ({acc * 100:.2f}%)")

print("\n========== PER-VIDEO PREDICTIONS ==========")
display_df = video_summary.copy()
display_df["pred_label"] = display_df["pred_by_prob"].map({1: "good", 0: "bad"})
display_df["correct"] = display_df["actual_num"] == display_df["pred_by_prob"]
display_df["mean_prob_good"] = display_df["mean_prob_good"].round(3)
display_df["good_frame_ratio"] = display_df["good_frame_ratio"].round(3)

print(
    display_df[
        ["video_name", "angle", "frames", "actual_label", "pred_label", "mean_prob_good", "good_frame_ratio", "correct"]
    ].to_string(index=False)
)
