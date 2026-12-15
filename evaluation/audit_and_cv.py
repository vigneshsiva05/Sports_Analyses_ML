import hashlib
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

ADV_PATH = Path("dataset/pushup_advanced_features.csv")
TEMP_PATH = Path("dataset/pushup_temporal_features.csv")

# ==========================================
# 1. AUDIT DUPLICATE / IDENTICAL VIDEOS
# ==========================================
print("========== 1. DUPLICATE VIDEO AUDIT ==========")
df = pd.read_csv(ADV_PATH)
feature_cols = [
    c for c in df.columns
    if c not in ("video_name", "label", "camera_angle", "frame_number")
]

video_hashes = {}
duplicates = []
for vname, grp in df.groupby("video_name"):
    grp_sorted = grp.sort_values("frame_number")
    arr = grp_sorted[feature_cols].round(6).to_numpy()
    h = hashlib.md5(arr.tobytes()).hexdigest()
    key = (len(grp_sorted), h)
    if key in video_hashes:
        duplicates.append((video_hashes[key], vname, len(grp_sorted), grp_sorted["label"].iloc[0]))
    else:
        video_hashes[key] = vname

print(f"Total videos in pushup_advanced_features.csv: {df['video_name'].nunique()}")
print(f"Exact duplicate feature-sequence video pairs: {len(duplicates)}")
for v1, v2, n_frames, lbl2 in duplicates:
    lbl1 = df.loc[df["video_name"] == v1, "label"].iloc[0]
    print(f"  - {v1} ({lbl1}) == {v2} ({lbl2}) [{n_frames} frames]")

# Check subject_017 and subject_019 feature means vs dataset means
print("\n========== 2. SUBJECT 017 & 019 SUMMARY ==========")
for subj in ["subject_017", "subject_019"]:
    sub = df[df["video_name"].str.startswith(subj)]
    print(f"\n{subj}:")
    print(
        sub.groupby(["video_name", "label"])[
            ["left_elbow", "right_elbow", "body_alignment_error", "elbow_symmetry", "hip_symmetry"]
        ].agg(["count", "mean"]).round(2).to_string()
    )

# ==========================================
# 3. 5-FOLD SUBJECT-INDEPENDENT CV (FRAME -> VIDEO)
# ==========================================
print("\n========== 3. 5-FOLD SUBJECT-INDEPENDENT CV (FRAME -> VIDEO, XGBoost) ==========")
df["subject"] = df["video_name"].str.extract(r"^(subject_\d+)")
df_clean = df.replace([np.inf, -np.inf], np.nan).dropna(subset=feature_cols + ["label", "video_name", "subject"]).copy()
df_clean = df_clean[df_clean["label"].isin(["good", "bad"])].copy()

X_f = df_clean[feature_cols]
y_f = (df_clean["label"] == "good").astype(int)
groups_f = df_clean["subject"]

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
frame_accs, video_prob_accs, video_prob_f1s = [], [], []
all_v_true, all_v_pred = [], []

for fold, (tr_idx, te_idx) in enumerate(cv.split(X_f, y_f, groups_f), start=1):
    clf = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1,
    )
    clf.fit(X_f.iloc[tr_idx], y_f.iloc[tr_idx])
    probs = clf.predict_proba(X_f.iloc[te_idx])[:, 1]
    preds = (probs >= 0.5).astype(int)

    f_acc = accuracy_score(y_f.iloc[te_idx], preds)
    frame_accs.append(f_acc)

    te_meta = df_clean.iloc[te_idx][["video_name"]].copy()
    te_meta["actual"] = y_f.iloc[te_idx].values
    te_meta["prob"] = probs
    v_grp = te_meta.groupby("video_name", as_index=False).agg(actual=("actual", "first"), prob=("prob", "mean"))
    v_pred = (v_grp["prob"] >= 0.5).astype(int)

    v_acc = accuracy_score(v_grp["actual"], v_pred)
    v_f1 = f1_score(v_grp["actual"], v_pred)
    video_prob_accs.append(v_acc)
    video_prob_f1s.append(v_f1)
    all_v_true.extend(v_grp["actual"].tolist())
    all_v_pred.extend(v_pred.tolist())

    print(f"Fold {fold}: frame_acc={f_acc*100:.2f}% | video_acc={v_acc*100:.2f}% ({len(v_grp)} videos) | video_f1={v_f1:.4f}")

print(f"Mean Frame Acc : {np.mean(frame_accs)*100:.2f}% +/- {np.std(frame_accs)*100:.2f}%")
print(f"Mean Video Acc : {np.mean(video_prob_accs)*100:.2f}% +/- {np.std(video_prob_accs)*100:.2f}%")
print(f"Overall Pooled Video Acc: {accuracy_score(all_v_true, all_v_pred)*100:.2f}% | F1: {f1_score(all_v_true, all_v_pred):.4f}")

# ==========================================
# 4. 5-FOLD SUBJECT-INDEPENDENT CV (TEMPORAL VIDEO FEATURES)
# ==========================================
print("\n========== 4. 5-FOLD SUBJECT-INDEPENDENT CV (TEMPORAL FEATURES) ==========")
tdf = pd.read_csv(TEMP_PATH)
tdf["subject"] = tdf["video_name"].str.extract(r"^(subject_\d+)")

X_t = tdf.drop(columns=["video_name", "label", "subject"])
y_t = (tdf["label"] == "good").astype(int)
groups_t = tdf["subject"]

cat_cols = ["camera_angle"]
num_cols = [c for c in X_t.columns if c not in cat_cols]

prep_tree = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ("num", "passthrough", num_cols),
])
prep_scaled = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ("num", StandardScaler(), num_cols),
])

models = {
    "Random Forest": Pipeline([
        ("prep", prep_tree),
        ("clf", RandomForestClassifier(n_estimators=300, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1)),
    ]),
    "Extra Trees": Pipeline([
        ("prep", prep_tree),
        ("clf", ExtraTreesClassifier(n_estimators=300, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1)),
    ]),
    "SVM (RBF)": Pipeline([
        ("prep", prep_scaled),
        ("clf", SVC(C=1.0, kernel="rbf", class_weight="balanced", random_state=42)),
    ]),
    "XGBoost": Pipeline([
        ("prep", prep_tree),
        ("clf", XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, eval_metric="logloss", n_jobs=-1)),
    ]),
}

for name, pipe in models.items():
    accs, f1s = [], []
    all_t, all_p = [], []
    for tr_idx, te_idx in cv.split(X_t, y_t, groups_t):
        pipe.fit(X_t.iloc[tr_idx], y_t.iloc[tr_idx])
        pred = pipe.predict(X_t.iloc[te_idx])
        accs.append(accuracy_score(y_t.iloc[te_idx], pred))
        f1s.append(f1_score(y_t.iloc[te_idx], pred))
        all_t.extend(y_t.iloc[te_idx].tolist())
        all_p.extend(pred.tolist())
    print(f"{name:14s}: mean_fold_acc={np.mean(accs)*100:.2f}% +/- {np.std(accs)*100:.2f}% | pooled_acc={accuracy_score(all_t, all_p)*100:.2f}% | pooled_f1={f1_score(all_t, all_p):.4f}")
