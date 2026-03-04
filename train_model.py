"""
=============================================================
  Social Media Addiction Detection System
  Model Training Script
=============================================================
  Run this script ONCE before launching the Django app.
  It will train a Logistic Regression model on the dataset,
  evaluate it, and save both the model and scaler to the
  'model/' folder as pickle files.

  Usage:
      python train_model.py
=============================================================
"""

import os
import pickle
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ─────────────────────────────────────────────
# 1. LOAD DATASET
# ─────────────────────────────────────────────
print("=" * 55)
print("  Social Media Addiction Detection — Model Training")
print("=" * 55)

dataset_path = "social_media_addiction_dataset.csv"

if not os.path.exists(dataset_path):
    raise FileNotFoundError(
        f"Dataset not found: '{dataset_path}'\n"
        "Please place the CSV file in the project root."
    )

df = pd.read_csv(dataset_path)
print(f"\n[✓] Dataset loaded successfully. Shape: {df.shape}")
print(f"    Columns: {df.columns.tolist()}")

# ─────────────────────────────────────────────
# 2. DEFINE FEATURES AND TARGET
# ─────────────────────────────────────────────
FEATURE_COLUMNS = [
    "Age",
    "Daily_Screen_Time",
    "Night_Usage",
    "Notifications_Checked",
    "Posts_Per_Day",
    "Mood_Swings",
    "Productivity_Loss",
]
TARGET_COLUMN = "Addiction"

# Verify all required columns exist
missing = [col for col in FEATURE_COLUMNS + [TARGET_COLUMN] if col not in df.columns]
if missing:
    raise ValueError(f"Missing columns in dataset: {missing}")

X = df[FEATURE_COLUMNS]
y = df[TARGET_COLUMN]

print(f"\n[✓] Features: {FEATURE_COLUMNS}")
print(f"    Target  : {TARGET_COLUMN}")
print(f"\n    Class distribution:")
print(f"      Not Addicted (0): {(y == 0).sum()}")
print(f"      Addicted     (1): {(y == 1).sum()}")

# ─────────────────────────────────────────────
# 3. TRAIN / TEST SPLIT
# ─────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,       # 80% train, 20% test
    random_state=42,
    stratify=y            # maintain class balance in both splits
)
print(f"\n[✓] Train/Test split: {len(X_train)} train | {len(X_test)} test")

# ─────────────────────────────────────────────
# 4. FEATURE SCALING (StandardScaler)
# ─────────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # fit ONLY on training data
X_test_scaled  = scaler.transform(X_test)         # transform test data

print("[✓] Feature scaling applied (StandardScaler).")

# ─────────────────────────────────────────────
# 5. TRAIN LOGISTIC REGRESSION MODEL
# ─────────────────────────────────────────────
model = LogisticRegression(
    max_iter=1000,        # enough iterations to converge
    random_state=42,
    solver="lbfgs",       # efficient for small/medium datasets
    C=1.0                 # regularization strength
)
model.fit(X_train_scaled, y_train)
print("[✓] Logistic Regression model trained.")

# ─────────────────────────────────────────────
# 6. EVALUATION
# ─────────────────────────────────────────────
y_pred = model.predict(X_test_scaled)
acc    = accuracy_score(y_test, y_pred)
cm     = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=["Not Addicted", "Addicted"])

print("\n" + "─" * 55)
print("  EVALUATION RESULTS")
print("─" * 55)
print(f"  Accuracy : {acc * 100:.2f}%")
print(f"\n  Confusion Matrix:")
print(f"    {cm}")
print(f"\n  Classification Report:")
print(report)
print("─" * 55)

# ─────────────────────────────────────────────
# 7. SAVE MODEL & SCALER USING PICKLE
# ─────────────────────────────────────────────
os.makedirs("model", exist_ok=True)

model_path  = os.path.join("model", "addiction_model.pkl")
scaler_path = os.path.join("model", "scaler.pkl")

with open(model_path, "wb") as f:
    pickle.dump(model, f)

with open(scaler_path, "wb") as f:
    pickle.dump(scaler, f)

print(f"\n[✓] Model  saved → {model_path}")
print(f"[✓] Scaler saved → {scaler_path}")
print("\n  Training complete! You can now run the Django app.")
print("=" * 55)
