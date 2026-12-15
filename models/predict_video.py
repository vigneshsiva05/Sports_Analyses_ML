
import pandas as pd
import joblib
from pathlib import Path

MODEL_PATH = Path("models/pushup_video_classifier.pkl")
DATA_PATH = Path("dataset/pushup_temporal_features.csv")

print("Loading trained model...")

model = joblib.load(MODEL_PATH)

print("Loading video features...")

df = pd.read_csv(DATA_PATH)

# Select one video for a basic pipeline test
sample = df.drop(columns=["video_name", "label"]).iloc[[0]]

prediction = model.predict(sample)[0]
probabilities = model.predict_proba(sample)[0]

print("\n========== PUSH-UP PREDICTION ==========")

print("Predicted form:", prediction)

for label, probability in zip(model.classes_, probabilities):
    print(f"{label}: {probability * 100:.2f}%")

print("\nPREDICTION TEST COMPLETED!")
