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
from xgboost import XGBClassifier

# ==========================================
# FILE PATHS
# ==========================================
TRAIN_PATH = Path("dataset/pushup_train.csv")
TEST_PATH = Path("dataset/pushup_test.csv")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "pushup_xgboost.pkl"

# ==========================================
# LOAD DATASETS
# ==========================================
print("Loading training and testing datasets...")
train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

feature_columns = [c for c in train_df.columns if c not in ("label", "video_name")]

X_train = train_df[feature_columns]
y_train = (train_df["label"] == "good").astype(int)

X_test = test_df[feature_columns]
y_test = (test_df["label"] == "good").astype(int)

print(f"Train samples: {len(X_train)} | Test samples: {len(X_test)} | Features: {len(feature_columns)}")

# ==========================================
# TRAIN XGBOOST
# ==========================================
print("\nTraining XGBoost classifier...")
model = XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric="logloss",
    n_jobs=-1,
)
model.fit(X_train, y_train)

# ==========================================
# EVALUATE ON UNSEEN ATHLETES
# ==========================================
y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\n========== XGBOOST EVALUATION (UNSEEN ATHLETES) ==========")
print(f"Accuracy : {acc:.4f} ({acc * 100:.2f}%)")
print(f"Precision: {prec:.4f}")
print(f"Recall   : {rec:.4f}")
print(f"F1-score : {f1:.4f}")

print("\nConfusion Matrix (rows=actual [bad, good], cols=pred [bad, good]):")
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["bad", "good"]))

# ==========================================
# SAVE MODEL
# ==========================================
joblib.dump(model, MODEL_PATH)
print(f"Model saved to {MODEL_PATH}")
