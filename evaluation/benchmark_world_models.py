from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from preprocessing.biomechanical_features import build_video_feature_table

df_lm = pd.read_csv("dataset/pushup_world_landmarks.csv")
vdf = build_video_feature_table(df_lm).dropna().copy()
vdf["subject"] = vdf["video_name"].str.extract(r"^(subject_\d+)")

print(f"Video feature table: {len(vdf)} videos, {vdf['subject'].nunique()} subjects, {vdf.shape[1] - 4} features")

# Top features by Cohen's d
num = vdf.drop(columns=["video_name", "label", "camera_angle", "subject"])
g, b = num[vdf["label"] == "good"], num[vdf["label"] == "bad"]
eff = []
for c in num.columns:
    pooled_sd = np.sqrt((g[c].std() ** 2 + b[c].std() ** 2) / 2)
    d = abs(g[c].mean() - b[c].mean()) / pooled_sd if pooled_sd > 1e-9 else 0.0
    eff.append((c, g[c].mean(), b[c].mean(), d))
eff_df = pd.DataFrame(eff, columns=["feature", "good_mean", "bad_mean", "effect_d"]).sort_values("effect_d", ascending=False)
print("\n========== TOP 20 FEATURES (WORLD + ASPECT-2D) ==========")
print(eff_df.head(20).to_string(index=False, float_format="%.4f"))

X = num
y = (vdf["label"] == "good").astype(int)
groups = vdf["subject"]
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

# Compare feature sets: all vs top-K selected inside CV
models = {
    "Random Forest (all)": RandomForestClassifier(n_estimators=500, max_depth=6, min_samples_leaf=2, random_state=42, n_jobs=-1),
    "Random Forest (K=20)": Pipeline([("k", SelectKBest(f_classif, k=20)), ("c", RandomForestClassifier(n_estimators=500, max_depth=6, min_samples_leaf=2, random_state=42, n_jobs=-1))]),
    "Extra Trees (all)": ExtraTreesClassifier(n_estimators=500, max_depth=6, min_samples_leaf=2, random_state=42, n_jobs=-1),
    "Extra Trees (K=20)": Pipeline([("k", SelectKBest(f_classif, k=20)), ("c", ExtraTreesClassifier(n_estimators=500, max_depth=6, min_samples_leaf=2, random_state=42, n_jobs=-1))]),
    "SVM RBF (all)": Pipeline([("s", StandardScaler()), ("c", SVC(C=1.0, kernel="rbf", random_state=42))]),
    "SVM RBF (K=20 C=1.5)": Pipeline([("s", StandardScaler()), ("k", SelectKBest(f_classif, k=20)), ("c", SVC(C=1.5, kernel="rbf", random_state=42))]),
    "SVM RBF (K=25 C=1.0)": Pipeline([("s", StandardScaler()), ("k", SelectKBest(f_classif, k=25)), ("c", SVC(C=1.0, kernel="rbf", random_state=42))]),
    "XGBoost (all d3)": XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, reg_lambda=2.0, random_state=42, eval_metric="logloss", n_jobs=-1),
    "XGBoost (K=15 d3)": Pipeline([("k", SelectKBest(f_classif, k=15)), ("c", XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, reg_lambda=2.0, random_state=42, eval_metric="logloss", n_jobs=-1))]),
    "XGBoost (K=25 d3)": Pipeline([("k", SelectKBest(f_classif, k=25)), ("c", XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, reg_lambda=2.0, random_state=42, eval_metric="logloss", n_jobs=-1))]),
    "LogReg L2 (K=20)": Pipeline([("s", StandardScaler()), ("k", SelectKBest(f_classif, k=20)), ("c", LogisticRegression(max_iter=1000, random_state=42))]),
}

print("\n========== 5-FOLD SUBJECT-INDEPENDENT CV (WORLD + ASPECT-2D) ==========")
for name, clf in models.items():
    accs = []
    all_t, all_p = [], []
    for tr, te in cv.split(X, y, groups):
        clf.fit(X.iloc[tr], y.iloc[tr])
        pred = clf.predict(X.iloc[te])
        accs.append(accuracy_score(y.iloc[te], pred))
        all_t.extend(y.iloc[te].tolist())
        all_p.extend(pred.tolist())
    print(f"{name:22s}: mean_fold={np.mean(accs)*100:.2f}% +/- {np.std(accs)*100:.2f}% | pooled={accuracy_score(all_t, all_p)*100:.2f}% | f1={f1_score(all_t, all_p):.4f}")
