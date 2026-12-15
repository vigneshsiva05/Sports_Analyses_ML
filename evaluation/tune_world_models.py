from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from preprocessing.biomechanical_features import compute_frame_features, aggregate_video_features, _pt_world, _angle_vec

df_lm = pd.read_csv("dataset/pushup_world_landmarks.csv")
df_lm = df_lm[df_lm["pose_detected"] == 1].copy()

# Compute standard frame features + extra form features (knee drop, torso incline, head drop)
framed = compute_frame_features(df_lm)
w_sh = (_pt_world(framed, 11) + _pt_world(framed, 12)) / 2
w_hp = (_pt_world(framed, 23) + _pt_world(framed, 24)) / 2
w_kn = (_pt_world(framed, 25) + _pt_world(framed, 26)) / 2
w_ak = (_pt_world(framed, 27) + _pt_world(framed, 28)) / 2
w_wr = (_pt_world(framed, 15) + _pt_world(framed, 16)) / 2

# Vertical knee sag relative to hip-ankle line (+ = knees dipping toward floor)
ha_vec = w_ak - w_hp
ha_len2 = np.sum(ha_vec * ha_vec, axis=1)
t_kn = np.where(ha_len2 > 1e-8, np.sum((w_kn - w_hp) * ha_vec, axis=1) / ha_len2, 0.5)
proj_kn = w_hp + t_kn[:, None] * ha_vec
framed["w_knee_sag_y"] = w_kn[:, 1] - proj_kn[:, 1]

# Knee-to-wrist vertical distance (catches kneeling push-ups!)
framed["w_knee_wrist_dy"] = w_wr[:, 1] - w_kn[:, 1]

# Torso angle relative to horizontal (0 deg = flat plank, higher = upright/piked)
torso_vec = w_sh - w_hp
torso_len = np.linalg.norm(torso_vec, axis=1)
framed["w_torso_incline"] = np.degrees(np.arcsin(np.clip(np.abs(torso_vec[:, 1]) / np.where(torso_len > 1e-6, torso_len, np.nan), 0, 1)))

rows = []
for vname, grp in framed.groupby("video_name"):
    feats = aggregate_video_features(grp)
    # Add extra form features
    for col in ["w_knee_sag_y", "w_knee_wrist_dy", "w_torso_incline"]:
        vals = grp[col].dropna()
        feats[f"{col}_mean"] = float(vals.mean())
        feats[f"{col}_p50"] = float(vals.median())
        feats[f"{col}_p90"] = float(np.percentile(vals, 90))
        feats[f"{col}_std"] = float(vals.std(ddof=0))
    # Oscillation / vertical shoulder velocity in world meters/s
    dt = grp["timestamp_ms"].diff().dropna() / 1000.0
    dt = dt.where(dt > 1e-4, 3.0 / max(float(grp["fps"].iloc[0]), 1.0))
    sh_vel = (grp["w_sh_wrist_dy"].diff().abs().iloc[1:] / dt.values).dropna()
    feats["w_sh_vert_vel_mean"] = float(sh_vel.mean()) if len(sh_vel) else 0.0
    feats["w_sh_vert_vel_p90"] = float(np.percentile(sh_vel, 90)) if len(sh_vel) else 0.0

    rows.append({
        "video_name": vname,
        "label": grp["label"].iloc[0],
        "subject": vname[:11],
        "camera_angle": grp["camera_angle"].iloc[0],
        **feats,
    })

vdf = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan).dropna().copy()
vdf["subject"] = vdf["video_name"].str.extract(r"^(subject_\d+)")

X = vdf.drop(columns=["video_name", "label", "subject", "camera_angle"])
y = (vdf["label"] == "good").astype(int)
groups = vdf["subject"]
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

# Check effect sizes of new features
g, b = X[y == 1], X[y == 0]
new_eff = []
for c in X.columns:
    sd = np.sqrt((g[c].std() ** 2 + b[c].std() ** 2) / 2)
    d = abs(g[c].mean() - b[c].mean()) / sd if sd > 1e-9 else 0.0
    new_eff.append((c, g[c].mean(), b[c].mean(), d))
print("Top 15 features overall:")
print(pd.DataFrame(new_eff, columns=["feature", "good", "bad", "d"]).sort_values("d", ascending=False).head(15).to_string(index=False, float_format="%.4f"))

# Compare tuned models across K=15..35
models = {
    "RF (K=20)": Pipeline([("k", SelectKBest(f_classif, k=20)), ("c", RandomForestClassifier(n_estimators=600, max_depth=6, min_samples_leaf=2, random_state=42, n_jobs=-1))]),
    "RF (K=30)": Pipeline([("k", SelectKBest(f_classif, k=30)), ("c", RandomForestClassifier(n_estimators=600, max_depth=6, min_samples_leaf=2, random_state=42, n_jobs=-1))]),
    "ExtraTrees (K=20)": Pipeline([("k", SelectKBest(f_classif, k=20)), ("c", ExtraTreesClassifier(n_estimators=600, max_depth=7, min_samples_leaf=2, random_state=42, n_jobs=-1))]),
    "ExtraTrees (K=30)": Pipeline([("k", SelectKBest(f_classif, k=30)), ("c", ExtraTreesClassifier(n_estimators=600, max_depth=7, min_samples_leaf=2, random_state=42, n_jobs=-1))]),
    "SVM RBF (K=20 C=1.5)": Pipeline([("s", StandardScaler()), ("k", SelectKBest(f_classif, k=20)), ("c", CalibratedClassifierCV(SVC(C=1.5, kernel="rbf", random_state=42), cv=3))]),
    "SVM RBF (K=30 C=1.0)": Pipeline([("s", StandardScaler()), ("k", SelectKBest(f_classif, k=30)), ("c", CalibratedClassifierCV(SVC(C=1.0, kernel="rbf", random_state=42), cv=3))]),
    "XGBoost (K=20 d3)": Pipeline([("k", SelectKBest(f_classif, k=20)), ("c", XGBClassifier(n_estimators=180, max_depth=3, learning_rate=0.04, subsample=0.8, colsample_bytree=0.7, reg_lambda=2.5, random_state=42, eval_metric="logloss", n_jobs=-1))]),
    "XGBoost (K=30 d3)": Pipeline([("k", SelectKBest(f_classif, k=30)), ("c", XGBClassifier(n_estimators=180, max_depth=3, learning_rate=0.04, subsample=0.8, colsample_bytree=0.7, reg_lambda=2.5, random_state=42, eval_metric="logloss", n_jobs=-1))]),
    "XGBoost (K=25 d2)": Pipeline([("k", SelectKBest(f_classif, k=25)), ("c", XGBClassifier(n_estimators=200, max_depth=2, learning_rate=0.04, subsample=0.8, colsample_bytree=0.7, reg_lambda=3.0, random_state=42, eval_metric="logloss", n_jobs=-1))]),
}

# Soft-voting ensemble combining all 4 families
ensemble = VotingClassifier(
    estimators=[
        ("rf", Pipeline([("k", SelectKBest(f_classif, k=25)), ("c", RandomForestClassifier(n_estimators=600, max_depth=6, min_samples_leaf=2, random_state=42, n_jobs=-1))])),
        ("et", Pipeline([("k", SelectKBest(f_classif, k=25)), ("c", ExtraTreesClassifier(n_estimators=600, max_depth=7, min_samples_leaf=2, random_state=42, n_jobs=-1))])),
        ("svm", Pipeline([("s", StandardScaler()), ("k", SelectKBest(f_classif, k=25)), ("c", CalibratedClassifierCV(SVC(C=1.5, kernel="rbf", random_state=42), cv=3))])),
        ("xgb", Pipeline([("k", SelectKBest(f_classif, k=25)), ("c", XGBClassifier(n_estimators=180, max_depth=3, learning_rate=0.04, subsample=0.8, colsample_bytree=0.7, reg_lambda=2.5, random_state=42, eval_metric="logloss", n_jobs=-1))])),
    ],
    voting="soft",
)
models["Ensemble (4-model)"] = ensemble

print("\n========== 5-FOLD SUBJECT-INDEPENDENT CV COMPARISON ==========")
results = []
best_preds = None
for name, clf in models.items():
    accs = []
    all_t, all_p, all_idx = [], [], []
    for tr, te in cv.split(X, y, groups):
        clf.fit(X.iloc[tr], y.iloc[tr])
        pred = clf.predict(X.iloc[te])
        accs.append(accuracy_score(y.iloc[te], pred))
        all_t.extend(y.iloc[te].tolist())
        all_p.extend(pred.tolist())
        all_idx.extend(te.tolist())
    pooled_acc = accuracy_score(all_t, all_p)
    pooled_f1 = f1_score(all_t, all_p)
    pooled_prec = precision_score(all_t, all_p)
    pooled_rec = recall_score(all_t, all_p)
    results.append((name, np.mean(accs), np.std(accs), pooled_acc, pooled_prec, pooled_rec, pooled_f1))
    print(f"{name:22s}: mean_fold={np.mean(accs)*100:.2f}% +/- {np.std(accs)*100:.2f}% | pooled={pooled_acc*100:.2f}% | prec={pooled_prec:.3f} | rec={pooled_rec:.3f} | f1={pooled_f1:.3f}")
    if name == "Ensemble (4-model)":
        best_preds = (all_idx, all_t, all_p)

if best_preds:
    idx, t, p = best_preds
    print("\nEnsemble Pooled Confusion Matrix [bad, good]:")
    print(confusion_matrix(t, p))
    sub_df = vdf.iloc[idx][["video_name", "camera_angle", "label"]].copy()
    sub_df["pred"] = ["good" if x == 1 else "bad" for x in p]
    print("\nEnsemble Accuracy by Camera Angle:")
    for ang, g_ang in sub_df.groupby("camera_angle"):
        acc = (g_ang["label"] == g_ang["pred"]).mean()
        print(f"  {ang:10s}: {(g_ang['label'] == g_ang['pred']).sum()}/{len(g_ang)} ({acc*100:.2f}%)")
