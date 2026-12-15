from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

LM_PATH = Path("dataset/pushup_landmarks.csv")
VR_PATH = Path("evaluation/video_report.csv")

lm = pd.read_csv(LM_PATH)
vr = pd.read_csv(VR_PATH)[["video", "width", "height", "fps"]].rename(columns={"video": "video_name"})
df = lm[lm["pose_detected"] == 1].merge(vr, on="video_name", how="left")
df["subject"] = df["video_name"].str.extract(r"^(subject_\d+)")

# Duplicate/conflicting videos identified in audit
DROP_VIDEOS = {
    "subject_013_push_up_good_side.mp4",  # duplicate of subject_010_push_up_good_side.mp4
    "subject_020_push_up_bad_side.mp4",   # duplicate of subject_014_push_up_bad_side.mp4
    "subject_019_push_up_bad_side.mp4",   # conflicting identical video
    "subject_019_push_up_good_side.mp4",
    "subject_023_push_up_bad_front.mp4",  # conflicting identical video
    "subject_023_push_up_good_front.mp4",
}
df = df[~df["video_name"].isin(DROP_VIDEOS)].copy()


def angle_vec(a, b, c):
    ba = a - b
    bc = c - b
    denom = np.linalg.norm(ba, axis=1) * np.linalg.norm(bc, axis=1)
    denom = np.where(denom < 1e-8, np.nan, denom)
    cos = np.clip(np.sum(ba * bc, axis=1) / denom, -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def pt3(d, idx):
    w = d["width"].to_numpy()
    h = d["height"].to_numpy()
    return np.column_stack([d[f"x_{idx}"].to_numpy() * w, d[f"y_{idx}"].to_numpy() * h, d[f"z_{idx}"].to_numpy() * w])


def pt2(d, idx):
    w = d["width"].to_numpy()
    h = d["height"].to_numpy()
    return np.column_stack([d[f"x_{idx}"].to_numpy() * w, d[f"y_{idx}"].to_numpy() * h])


ls, rs = pt3(df, 11), pt3(df, 12)
le, re = pt3(df, 13), pt3(df, 14)
lw, rw = pt3(df, 15), pt3(df, 16)
lh, rh = pt3(df, 23), pt3(df, 24)
lk, rk = pt3(df, 25), pt3(df, 26)
la, ra = pt3(df, 27), pt3(df, 28)
nose = pt3(df, 0)

sh, hp, kn, ak, wr = (ls + rs) / 2, (lh + rh) / 2, (lk + rk) / 2, (la + ra) / 2, (lw + rw) / 2

ls2, rs2 = pt2(df, 11), pt2(df, 12)
le2, re2 = pt2(df, 13), pt2(df, 14)
lw2, rw2 = pt2(df, 15), pt2(df, 16)
lh2, rh2 = pt2(df, 23), pt2(df, 24)
lk2, rk2 = pt2(df, 25), pt2(df, 26)
la2, ra2 = pt2(df, 27), pt2(df, 28)
sh2, hp2, ak2, wr2 = (ls2 + rs2) / 2, (lh2 + rh2) / 2, (la2 + ra2) / 2, (lw2 + rw2) / 2

body_scale = np.linalg.norm(sh - ak, axis=1)
body_scale2 = np.linalg.norm(sh2 - ak2, axis=1)
sh_width2 = np.linalg.norm(ls2 - rs2, axis=1)

df["elbow_2d"] = (angle_vec(ls2, le2, lw2) + angle_vec(rs2, re2, rw2)) / 2
df["elbow_3d"] = (angle_vec(ls, le, lw) + angle_vec(rs, re, rw)) / 2
df["sh_3d"] = (angle_vec(le, ls, lh) + angle_vec(re, rs, rh)) / 2
df["hip_3d"] = (angle_vec(ls, lh, lk) + angle_vec(rs, rh, rk)) / 2
df["knee_3d"] = (angle_vec(lh, lk, la) + angle_vec(rh, rk, ra)) / 2
df["align_err_3d"] = 180.0 - angle_vec(sh, hp, ak)
df["align_err_2d"] = 180.0 - angle_vec(sh2, hp2, ak2)

# Signed hip sag in 2D
vec = ak2 - sh2
len2 = np.sum(vec * vec, axis=1)
t = np.where(len2 > 1e-8, np.sum((hp2 - sh2) * vec, axis=1) / len2, 0.5)
proj = sh2 + t[:, None] * vec
df["hip_sag_2d"] = (hp2[:, 1] - proj[:, 1]) / np.where(body_scale2 > 1e-8, body_scale2, np.nan)

# View-proxy ratio (automatically distinguishes front vs diagonal vs side without ground-truth camera_angle label!)
df["view_sh_body_ratio2d"] = sh_width2 / np.where(body_scale2 > 1e-8, body_scale2, np.nan)
df["sh_wrist_dy"] = (wr2[:, 1] - sh2[:, 1]) / np.where(body_scale2 > 1e-8, body_scale2, np.nan)
df["elbow_flare_ratio"] = np.linalg.norm(le - re, axis=1) / np.where(np.linalg.norm(ls - rs, axis=1) > 1e-8, np.linalg.norm(ls - rs, axis=1), np.nan)
df["elbow_sym"] = np.abs(angle_vec(ls2, le2, lw2) - angle_vec(rs2, re2, rw2))
df["hip_sym"] = np.abs(angle_vec(ls, lh, lk) - angle_vec(rs, rh, rk))

records = []
for vname, grp in df.groupby("video_name"):
    grp = grp.sort_values("frame_number")
    fps = grp["fps"].iloc[0] if pd.notna(grp["fps"].iloc[0]) else 15.0
    dt = 3.0 / fps  # sampled every 3 frames
    vel = grp["elbow_2d"].diff().abs().dropna() / dt

    rec = {
        "video_name": vname,
        "label": grp["label"].iloc[0],
        "subject": grp["subject"].iloc[0],
        "camera_angle": grp["camera_angle"].iloc[0],
        # Compact curated features (no camera_angle string needed!)
        "sh_3d_mean": grp["sh_3d"].mean(),
        "sh_3d_p50": grp["sh_3d"].median(),
        "sh_3d_p90": np.nanpercentile(grp["sh_3d"], 90),
        "elbow_2d_mean": grp["elbow_2d"].mean(),
        "elbow_2d_p10": np.nanpercentile(grp["elbow_2d"], 10),
        "elbow_2d_p50": grp["elbow_2d"].median(),
        "elbow_2d_p90": np.nanpercentile(grp["elbow_2d"], 90),
        "elbow_2d_iqr": np.nanpercentile(grp["elbow_2d"], 90) - np.nanpercentile(grp["elbow_2d"], 10),
        "elbow_2d_std": grp["elbow_2d"].std(ddof=0),
        "hip_3d_mean": grp["hip_3d"].mean(),
        "hip_3d_p10": np.nanpercentile(grp["hip_3d"], 10),
        "hip_3d_p90": np.nanpercentile(grp["hip_3d"], 90),
        "knee_3d_mean": grp["knee_3d"].mean(),
        "knee_3d_std": grp["knee_3d"].std(ddof=0),
        "align_err_3d_mean": grp["align_err_3d"].mean(),
        "align_err_3d_p10": np.nanpercentile(grp["align_err_3d"], 10),
        "align_err_3d_p90": np.nanpercentile(grp["align_err_3d"], 90),
        "align_err_2d_p50": grp["align_err_2d"].median(),
        "hip_sag_2d_mean": grp["hip_sag_2d"].mean(),
        "hip_sag_2d_p50": grp["hip_sag_2d"].median(),
        "elbow_vel_mean": vel.mean() if len(vel) else 0.0,
        "view_sh_body_ratio2d": grp["view_sh_body_ratio2d"].median(),
        "elbow_flare_mean": grp["elbow_flare_ratio"].mean(),
        "elbow_sym_mean": grp["elbow_sym"].mean(),
        "hip_sym_mean": grp["hip_sym"].mean(),
    }

    p25 = np.nanpercentile(grp["elbow_2d"], 25)
    p75 = np.nanpercentile(grp["elbow_2d"], 75)
    bot = grp[grp["elbow_2d"] <= p25]
    top = grp[grp["elbow_2d"] >= p75]
    rec["bot_sh_3d"] = bot["sh_3d"].mean()
    rec["bot_align_err_3d"] = bot["align_err_3d"].mean()
    rec["bot_hip_sag_2d"] = bot["hip_sag_2d"].mean()
    rec["rep_depth_2d"] = top["elbow_2d"].mean() - bot["elbow_2d"].mean()
    rec["sh_drop_range"] = top["sh_wrist_dy"].mean() - bot["sh_wrist_dy"].mean()
    records.append(rec)

vdf = pd.DataFrame(records).replace([np.inf, -np.inf], np.nan).dropna()
print(f"Compact dataset: {len(vdf)} videos, {vdf['subject'].nunique()} subjects, {vdf.shape[1]-4} features")

X = vdf.drop(columns=["video_name", "label", "subject", "camera_angle"])
y = (vdf["label"] == "good").astype(int)
groups = vdf["subject"]
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

candidates = {
    "LogReg (L2)": Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=0.5, max_iter=1000, random_state=42))]),
    "SVM (RBF C=1)": Pipeline([("s", StandardScaler()), ("c", SVC(C=1.0, kernel="rbf", probability=True, random_state=42))]),
    "SVM (RBF C=2)": Pipeline([("s", StandardScaler()), ("c", SVC(C=2.0, kernel="rbf", probability=True, random_state=42))]),
    "SVM (K=15 C=1.5)": Pipeline([("s", StandardScaler()), ("k", SelectKBest(f_classif, k=15)), ("c", SVC(C=1.5, kernel="rbf", probability=True, random_state=42))]),
    "Random Forest": RandomForestClassifier(n_estimators=500, max_depth=6, min_samples_leaf=2, random_state=42, n_jobs=-1),
    "Extra Trees": ExtraTreesClassifier(n_estimators=500, max_depth=6, min_samples_leaf=2, random_state=42, n_jobs=-1),
    "XGBoost (d3)": XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, reg_lambda=2.0, random_state=42, eval_metric="logloss", n_jobs=-1),
    "XGBoost (K=15 d3)": Pipeline([("k", SelectKBest(f_classif, k=15)), ("c", XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, reg_lambda=2.0, random_state=42, eval_metric="logloss", n_jobs=-1))]),
}

print("\n========== 5-FOLD SUBJECT-INDEPENDENT CV (NO camera_angle METADATA NEEDED) ==========")
for name, clf in candidates.items():
    accs = []
    all_t, all_p = [], []
    for tr, te in cv.split(X, y, groups):
        clf.fit(X.iloc[tr], y.iloc[tr])
        pred = clf.predict(X.iloc[te])
        accs.append(accuracy_score(y.iloc[te], pred))
        all_t.extend(y.iloc[te].tolist())
        all_p.extend(pred.tolist())
    print(f"{name:18s}: mean_fold={np.mean(accs)*100:.2f}% +/- {np.std(accs)*100:.2f}% | pooled={accuracy_score(all_t, all_p)*100:.2f}% | f1={f1_score(all_t, all_p):.4f}")
