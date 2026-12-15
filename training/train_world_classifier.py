from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from preprocessing.biomechanical_features import build_video_feature_table

LANDMARKS_PATH = Path("dataset/pushup_world_landmarks.csv")
FEATURES_OUT = Path("dataset/pushup_world_video_features.csv")
MODEL_OUT = Path("models/pushup_model/pushup_world_ensemble.pkl")


def build_ensemble() -> VotingClassifier:
    return VotingClassifier(
        estimators=[
            (
                "rf",
                Pipeline([
                    ("imp", SimpleImputer(strategy="median")),
                    ("k", SelectKBest(f_classif, k=25)),
                    ("c", RandomForestClassifier(n_estimators=600, max_depth=6, min_samples_leaf=2, random_state=42, n_jobs=-1)),
                ]),
            ),
            (
                "et",
                Pipeline([
                    ("imp", SimpleImputer(strategy="median")),
                    ("k", SelectKBest(f_classif, k=25)),
                    ("c", ExtraTreesClassifier(n_estimators=600, max_depth=7, min_samples_leaf=2, random_state=42, n_jobs=-1)),
                ]),
            ),
            (
                "svm",
                Pipeline([
                    ("imp", SimpleImputer(strategy="median")),
                    ("s", StandardScaler()),
                    ("k", SelectKBest(f_classif, k=25)),
                    ("c", CalibratedClassifierCV(SVC(C=1.5, kernel="rbf", random_state=42), cv=3)),
                ]),
            ),
            (
                "xgb",
                Pipeline([
                    ("imp", SimpleImputer(strategy="median")),
                    ("k", SelectKBest(f_classif, k=25)),
                    ("c", XGBClassifier(
                        n_estimators=180,
                        max_depth=3,
                        learning_rate=0.04,
                        subsample=0.8,
                        colsample_bytree=0.7,
                        reg_lambda=2.5,
                        random_state=42,
                        eval_metric="logloss",
                        n_jobs=-1,
                    )),
                ]),
            ),
        ],
        voting="soft",
    )


def main():
    print("Loading clean 3D world landmarks...")
    lm = pd.read_csv(LANDMARKS_PATH)
    vdf = build_video_feature_table(lm).dropna().copy()
    vdf["subject"] = vdf["video_name"].str.extract(r"^(subject_\d+)")

    FEATURES_OUT.parent.mkdir(parents=True, exist_ok=True)
    vdf.to_csv(FEATURES_OUT, index=False)
    print(f"Saved clean video feature table ({len(vdf)} videos, {vdf['subject'].nunique()} subjects) -> {FEATURES_OUT}")

    feature_columns = [c for c in vdf.columns if c not in ("video_name", "label", "camera_angle", "subject")]
    X = vdf[feature_columns]
    y = (vdf["label"] == "good").astype(int)
    groups = vdf["subject"]

    # 1. Verify subject-disjoint 80/20 split (zero athlete overlap)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tr_idx, te_idx = next(gss.split(X, y, groups))
    overlap = set(groups.iloc[tr_idx]) & set(groups.iloc[te_idx])
    assert len(overlap) == 0, f"Athlete overlap detected: {overlap}"

    holdout_model = build_ensemble()
    holdout_model.fit(X.iloc[tr_idx], y.iloc[tr_idx])
    holdout_pred = holdout_model.predict(X.iloc[te_idx])
    print("\n========== HOLDOUT UNSEEN ATHLETES (80/20 SPLIT, 0 OVERLAP) ==========")
    print(f"Train videos: {len(tr_idx)} ({groups.iloc[tr_idx].nunique()} athletes) | Test videos: {len(te_idx)} ({groups.iloc[te_idx].nunique()} athletes)")
    print(f"Accuracy : {accuracy_score(y.iloc[te_idx], holdout_pred) * 100:.2f}%")
    print(f"Precision: {precision_score(y.iloc[te_idx], holdout_pred):.4f}")
    print(f"Recall   : {recall_score(y.iloc[te_idx], holdout_pred):.4f}")
    print(f"F1-score : {f1_score(y.iloc[te_idx], holdout_pred):.4f}")
    print("Confusion Matrix [bad, good]:")
    print(confusion_matrix(y.iloc[te_idx], holdout_pred))

    # 2. 5-Fold Subject-Independent CV across all 24 athletes
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    fold_accs, all_t, all_p = [], [], []
    for fold, (tr, te) in enumerate(cv.split(X, y, groups), start=1):
        m = build_ensemble()
        m.fit(X.iloc[tr], y.iloc[tr])
        p = m.predict(X.iloc[te])
        acc = accuracy_score(y.iloc[te], p)
        fold_accs.append(acc)
        all_t.extend(y.iloc[te].tolist())
        all_p.extend(p.tolist())
        print(f"CV Fold {fold}: {acc * 100:.2f}% ({len(te)} videos)")

    print("\n========== 5-FOLD SUBJECT-INDEPENDENT CV (24 ATHLETES) ==========")
    print(f"Mean Fold Accuracy: {np.mean(fold_accs) * 100:.2f}% +/- {np.std(fold_accs) * 100:.2f}%")
    print(f"Pooled Accuracy   : {accuracy_score(all_t, all_p) * 100:.2f}%")
    print(f"Pooled F1-score   : {f1_score(all_t, all_p):.4f}")
    print("\nClassification Report:")
    print(classification_report(all_t, all_p, target_names=["bad", "good"]))

    # 3. Fit final production ensemble on all 138 clean videos
    final_model = build_ensemble()
    final_model.fit(X, y)

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final_model, "feature_columns": feature_columns, "classes": ["bad", "good"]}, MODEL_OUT)
    print(f"Saved final production model bundle -> {MODEL_OUT}")


if __name__ == "__main__":
    main()
