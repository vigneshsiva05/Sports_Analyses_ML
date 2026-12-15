from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

LM_PATH = Path("dataset/pushup_landmarks.csv")
VR_PATH = Path("evaluation/video_report.csv")

lm = pd.read_csv(LM_PATH)
vr = pd.read_csv(VR_PATH)[["video", "width", "height", "fps"]].rename(columns={"video": "video_name"})

df = lm[lm["pose_detected"] == 1].merge(vr, on="video_name", how="left")
df["subject"] = df["video_name"].str.extract(r"^(subject_\d+)")

# Duplicate/conflicting videos identified in audit
bad_duplicates = {
    "subject_013_push_up_good_side.mp4",  # exact copy of subject_010_push_up_good_side.mp4
    "subject_020_push_up_bad_side.mp4",   # exact copy of subject_014_push_up_bad_side.mp4
    "subject_019_push_up_bad_side.mp4",   # conflicting identical video with good
    "subject_019_push_up_good_side.mp4",
    "subject_023_push_up_bad_front.mp4",  # conflicting identical video with good
    "subject_023_push_up_good_front.mp4",
}

def angle_vec(a, b, c):
    ba = a - b
    bc = c - b
    denom = np.linalg.norm(ba, axis=1) * np.linalg.norm(bc, axis=1)
    denom = np.where(denom < 1e-8, np.nan, denom)
    cos = np.sum(ba * bc, axis=1) / denom
    cos = np.clip(cos, -1.0, 1.0)
    return np.degrees(np.arccos(cos))

def pt3(d, idx, aspect_fix=True):
    w = d["width"].to_numpy() if aspect_fix else 1.0
    h = d["height"].to_numpy() if aspect_fix else 1.0
    return np.column_stack([d[f"x_{idx}"].to_numpy() * w, d[f"y_{idx}"].to_numpy() * h, d[f"z_{idx}"].to_numpy() * w])

def pt2(d, idx, aspect_fix=True):
    w = d["width"].to_numpy() if aspect_fix else 1.0
    h = d["height"].to_numpy() if aspect_fix else 1.0
    return np.column_stack([d[f"x_{idx}"].to_numpy() * w, d[f"y_{idx}"].to_numpy() * h])

def build_video_dataset(data: pd.DataFrame, aspect_fix: bool = True, drop_dups: bool = True) -> pd.DataFrame:
    d = data.copy()
    if drop_dups:
        d = d[~d["video_name"].isin(bad_duplicates)].copy()

    # 3D aspect-corrected points
    ls, rs = pt3(d, 11, aspect_fix), pt3(d, 12, aspect_fix)
    le, re = pt3(d, 13, aspect_fix), pt3(d, 14, aspect_fix)
    lw, rw = pt3(d, 15, aspect_fix), pt3(d, 16, aspect_fix)
    lh, rh = pt3(d, 23, aspect_fix), pt3(d, 24, aspect_fix)
    lk, rk = pt3(d, 25, aspect_fix), pt3(d, 26, aspect_fix)
    la, ra = pt3(d, 27, aspect_fix), pt3(d, 28, aspect_fix)
    nose = pt3(d, 0, aspect_fix)

    sh = (ls + rs) / 2
    hp = (lh + rh) / 2
    kn = (lk + rk) / 2
    ak = (la + ra) / 2
    wr = (lw + rw) / 2

    # 2D aspect-corrected points (image plane)
    ls2, rs2 = pt2(d, 11, aspect_fix), pt2(d, 12, aspect_fix)
    le2, re2 = pt2(d, 13, aspect_fix), pt2(d, 14, aspect_fix)
    lw2, rw2 = pt2(d, 15, aspect_fix), pt2(d, 16, aspect_fix)
    lh2, rh2 = pt2(d, 23, aspect_fix), pt2(d, 24, aspect_fix)
    lk2, rk2 = pt2(d, 25, aspect_fix), pt2(d, 26, aspect_fix)
    la2, ra2 = pt2(d, 27, aspect_fix), pt2(d, 28, aspect_fix)
    sh2 = (ls2 + rs2) / 2
    hp2 = (lh2 + rh2) / 2
    ak2 = (la2 + ra2) / 2
    wr2 = (lw2 + rw2) / 2

    body_scale = np.linalg.norm(sh - ak, axis=1)
    body_scale2 = np.linalg.norm(sh2 - ak2, axis=1)

    d["l_elbow_3d"] = angle_vec(ls, le, lw)
    d["r_elbow_3d"] = angle_vec(rs, re, rw)
    d["elbow_3d"] = (d["l_elbow_3d"] + d["r_elbow_3d"]) / 2
    d["l_elbow_2d"] = angle_vec(ls2, le2, lw2)
    d["r_elbow_2d"] = angle_vec(rs2, re2, rw2)
    d["elbow_2d"] = (d["l_elbow_2d"] + d["r_elbow_2d"]) / 2

    d["l_sh_3d"] = angle_vec(le, ls, lh)
    d["r_sh_3d"] = angle_vec(re, rs, rh)
    d["sh_3d"] = (d["l_sh_3d"] + d["r_sh_3d"]) / 2

    d["l_hip_3d"] = angle_vec(ls, lh, lk)
    d["r_hip_3d"] = angle_vec(rs, rh, rk)
    d["hip_3d"] = (d["l_hip_3d"] + d["r_hip_3d"]) / 2

    d["l_knee_3d"] = angle_vec(lh, lk, la)
    d["r_knee_3d"] = angle_vec(rh, rk, ra)
    d["knee_3d"] = (d["l_knee_3d"] + d["r_knee_3d"]) / 2

    d["align_err_3d"] = 180.0 - angle_vec(sh, hp, ak)
    d["align_err_2d"] = 180.0 - angle_vec(sh2, hp2, ak2)

    # Signed hip sag in 2D image coordinates: positive y is DOWN.
    # Line from sh2 to ak2: interpolated y at hip x-position (or projection along sh->ak)
    vec = ak2 - sh2
    len2 = np.sum(vec * vec, axis=1)
    t = np.where(len2 > 1e-8, np.sum((hp2 - sh2) * vec, axis=1) / len2, 0.5)
    proj = sh2 + t[:, None] * vec
    # signed vertical offset of hip relative to shoulder-ankle line (+ = hip sagging down, - = piking up)
    d["hip_sag_2d"] = (hp2[:, 1] - proj[:, 1]) / np.where(body_scale2 > 1e-8, body_scale2, np.nan)
    d["knee_sag_2d"] = (
        ((lk2[:, 1] + rk2[:, 1]) / 2 - (sh2[:, 1] + t * 1.5 * vec[:, 1]))
        / np.where(body_scale2 > 1e-8, body_scale2, np.nan)
    )
    # Shoulder-to-wrist height ratio normalized by body_scale2 (depth proxy)
    d["sh_wrist_dy"] = (wr2[:, 1] - sh2[:, 1]) / np.where(body_scale2 > 1e-8, body_scale2, np.nan)
    d["hip_wrist_dy"] = (wr2[:, 1] - hp2[:, 1]) / np.where(body_scale2 > 1e-8, body_scale2, np.nan)
    d["nose_sh_dy"] = (nose[:, 1] - sh[:, 1]) / np.where(body_scale > 1e-8, body_scale, np.nan)

    d["elbow_sym_3d"] = np.abs(d["l_elbow_3d"] - d["r_elbow_3d"])
    d["sh_sym_3d"] = np.abs(d["l_sh_3d"] - d["r_sh_3d"])
    d["hip_sym_3d"] = np.abs(d["l_hip_3d"] - d["r_hip_3d"])
    d["elbow_flare_ratio"] = np.linalg.norm(le - re, axis=1) / np.where(np.linalg.norm(ls - rs, axis=1) > 1e-8, np.linalg.norm(ls - rs, axis=1), np.nan)
    d["wrist_width_ratio"] = np.linalg.norm(lw - rw, axis=1) / np.where(np.linalg.norm(ls - rs, axis=1) > 1e-8, np.linalg.norm(ls - rs, axis=1), np.nan)

    feat_cols = [
        "elbow_3d", "elbow_2d", "sh_3d", "hip_3d", "knee_3d",
        "align_err_3d", "align_err_2d", "hip_sag_2d",
        "sh_wrist_dy", "hip_wrist_dy", "nose_sh_dy",
        "elbow_sym_3d", "sh_sym_3d", "hip_sym_3d",
        "elbow_flare_ratio", "wrist_width_ratio",
    ]

    records = []
    for vname, grp in d.groupby("video_name"):
        grp = grp.sort_values("frame_number")
        rec = {
            "video_name": vname,
            "label": grp["label"].iloc[0],
            "subject": grp["subject"].iloc[0],
            "camera_angle": grp["camera_angle"].iloc[0],
            "n_frames": len(grp),
        }
        for col in feat_cols:
            vals = grp[col].dropna()
            if len(vals) == 0:
                rec[f"{col}_mean"] = np.nan
                rec[f"{col}_std"] = np.nan
                rec[f"{col}_p10"] = np.nan
                rec[f"{col}_p50"] = np.nan
                rec[f"{col}_p90"] = np.nan
                rec[f"{col}_iqr"] = np.nan
            else:
                rec[f"{col}_mean"] = vals.mean()
                rec[f"{col}_std"] = vals.std(ddof=0)
                p10, p50, p90 = np.percentile(vals, [10, 50, 90])
                rec[f"{col}_p10"] = p10
                rec[f"{col}_p50"] = p50
                rec[f"{col}_p90"] = p90
                rec[f"{col}_iqr"] = p90 - p10

        # Bottom-of-rep posture (lowest 25% elbow_3d frames)
        if grp["elbow_3d"].notna().sum() >= 4:
            thresh = np.nanpercentile(grp["elbow_3d"], 25)
            bot = grp[grp["elbow_3d"] <= thresh]
            top = grp[grp["elbow_3d"] >= np.nanpercentile(grp["elbow_3d"], 75)]
            rec["bot_align_err_3d"] = bot["align_err_3d"].mean()
            rec["bot_hip_3d"] = bot["hip_3d"].mean()
            rec["bot_knee_3d"] = bot["knee_3d"].mean()
            rec["bot_sh_3d"] = bot["sh_3d"].mean()
            rec["bot_hip_sag_2d"] = bot["hip_sag_2d"].mean()
            rec["top_elbow_3d"] = top["elbow_3d"].mean()
            rec["bot_elbow_3d"] = bot["elbow_3d"].mean()
            rec["rep_depth_3d"] = rec["top_elbow_3d"] - rec["bot_elbow_3d"]
            rec["bot_sh_wrist_dy"] = bot["sh_wrist_dy"].mean()
            rec["top_sh_wrist_dy"] = top["sh_wrist_dy"].mean()
            rec["sh_drop_range"] = rec["top_sh_wrist_dy"] - rec["bot_sh_wrist_dy"]
        else:
            for k in [
                "bot_align_err_3d", "bot_hip_3d", "bot_knee_3d", "bot_sh_3d",
                "bot_hip_sag_2d", "top_elbow_3d", "bot_elbow_3d", "rep_depth_3d",
                "bot_sh_wrist_dy", "top_sh_wrist_dy", "sh_drop_range",
            ]:
                rec[k] = np.nan

        # Velocity / smoothness
        vel = grp["elbow_3d"].diff().abs().dropna()
        rec["elbow_vel_mean"] = vel.mean() if len(vel) else np.nan
        rec["elbow_vel_std"] = vel.std(ddof=0) if len(vel) else np.nan
        records.append(rec)

    out = pd.DataFrame(records).replace([np.inf, -np.inf], np.nan).dropna()
    return out


def eval_cv(vdf: pd.DataFrame, title: str):
    print(f"\n========== {title} (videos={len(vdf)}, subjects={vdf['subject'].nunique()}) ==========")
    X = vdf.drop(columns=["video_name", "label", "subject"])
    y = (vdf["label"] == "good").astype(int)
    groups = vdf["subject"]

    cat_cols = ["camera_angle"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    prep_tree = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", "passthrough", num_cols),
    ])
    prep_scaled = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", StandardScaler(), num_cols),
    ])

    models = {
        "Random Forest": Pipeline([("p", prep_tree), ("c", RandomForestClassifier(n_estimators=400, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1))]),
        "Extra Trees": Pipeline([("p", prep_tree), ("c", ExtraTreesClassifier(n_estimators=400, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1))]),
        "SVM (RBF)": Pipeline([("p", prep_scaled), ("c", SVC(C=1.5, kernel="rbf", class_weight="balanced", random_state=42))]),
        "XGBoost": Pipeline([("p", prep_tree), ("c", XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, random_state=42, eval_metric="logloss", n_jobs=-1))]),
    }
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for name, pipe in models.items():
        accs = []
        all_t, all_p = [], []
        for tr, te in cv.split(X, y, groups):
            pipe.fit(X.iloc[tr], y.iloc[tr])
            pred = pipe.predict(X.iloc[te])
            accs.append(accuracy_score(y.iloc[te], pred))
            all_t.extend(y.iloc[te].tolist())
            all_p.extend(pred.tolist())
        print(f"{name:14s}: mean_fold={np.mean(accs)*100:.2f}% +/- {np.std(accs)*100:.2f}% | pooled={accuracy_score(all_t, all_p)*100:.2f}% | f1={f1_score(all_t, all_p):.4f}")


v_raw = build_video_dataset(df, aspect_fix=False, drop_dups=True)
eval_cv(v_raw, "CLEANED + NEW TEMPORAL (NO ASPECT FIX)")

v_fixed = build_video_dataset(df, aspect_fix=True, drop_dups=True)
eval_cv(v_fixed, "CLEANED + NEW TEMPORAL + ASPECT FIX")
