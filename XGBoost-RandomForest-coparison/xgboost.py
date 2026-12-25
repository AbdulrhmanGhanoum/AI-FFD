import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import average_precision_score

# ==========================================
# 1. CHRONOLOGICAL DATASET SPLIT
# ==========================================

data["end_date"] = pd.to_datetime(data["end_date"])
data = data.sort_values("end_date")

# Training: 2006-2020
train = data[
    data["end_date"] < "2020-12-25"
]

# Validation: 2021
val = data[
    (data["end_date"] >= "2021-01-01") &
    (data["end_date"] < "2021-12-25")
]

# Testing: 2022
test = data[
    (data["end_date"] >= "2022-01-01") &
    (data["end_date"] < "2023-01-01")
]

X_train = train[features]
y_train = train["target"]

X_val = val[features]
y_val = val["target"]

X_test = test[features]
y_test = test["target"]

# ==========================================
# 2. CHECK DATASET DISTRIBUTION
# ==========================================

for name, subset in [
    ("Training", train),
    ("Validation", val),
    ("Testing", test)
]:
    print(f"\n{name} dataset:")
    print("Samples:", len(subset))
    print("Start:", subset["end_date"].min())
    print("End:", subset["end_date"].max())
    print(subset["target"].value_counts())

    assert subset["target"].nunique() == 2, (
        f"{name} dataset lacks both classes!"
    )

# ==========================================
# 3. CLASS IMBALANCE CALCULATION
# ==========================================

ratio = (
    (y_train == 0).sum() /
    (y_train == 1).sum()
)

print("\nClass weight ratio:", ratio)

# ==========================================
# 4. XGBOOST HYPERPARAMETER OPTIMIZATION
# ==========================================

best_ap = -1
best_params = None
model = None

for depth in [3, 5, 7]:
    for weight in [1, ratio]:

        candidate = XGBClassifier(
            n_estimators=500,
            max_depth=depth,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2,
            scale_pos_weight=weight,
            objective="binary:logistic",
            eval_metric="aucpr",
            random_state=42,
            tree_method="hist",
            n_jobs=-1
        )

        candidate.fit(X_train, y_train)

        scores = candidate.predict_proba(X_val)[:, 1]

        ap = average_precision_score(
            y_val, scores
        )

        print(
            f"Depth={depth}, "
            f"Weight={weight:.2f}, "
            f"AP={ap:.4f}"
        )

        if ap > best_ap:
            best_ap = ap
            model = candidate
            best_params = {
                "max_depth": depth,
                "scale_pos_weight": weight
            }

print("\nBest parameters:", best_params)
print("Best validation AP:", best_ap)

# ==========================================
# 5. THRESHOLD OPTIMIZATION
# ==========================================

from sklearn.metrics import fbeta_score

val_prob = model.predict_proba(X_val)[:, 1]

thresholds = np.arange(0.01, 1, 0.01)

scores = [
    fbeta_score(
        y_val,
        (val_prob >= t).astype(int),
        beta=2,
        zero_division=0
    )
    for t in thresholds
]

best_threshold = thresholds[np.argmax(scores)]

print("\nOptimal threshold:", best_threshold)
print("Validation F2:", max(scores))

# ==========================================
# 6. FINAL PERFORMANCE EVALUATION
# ==========================================

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt

prob = model.predict_proba(X_test)[:, 1]
pred = (prob >= best_threshold).astype(int)

print("\n===== FINAL TEST RESULTS =====")
print("Threshold:", best_threshold)
print("Accuracy:", accuracy_score(y_test, pred))
print("Precision:", precision_score(
    y_test, pred, zero_division=0
))
print("Recall:", recall_score(y_test, pred))
print("F1 Score:", f1_score(y_test, pred))
print("Average Precision:",
      average_precision_score(y_test, prob))
print("AP Baseline:", y_test.mean())
print("ROC-AUC:", roc_auc_score(y_test, prob))

# ==========================================
# 7. CONFUSION MATRIX
# ==========================================

ConfusionMatrixDisplay.from_predictions(
    y_test,
    pred,
    labels=[0, 1],
    display_labels=["No Fire", "Fire"],
    cmap="Blues"
)

plt.title("AI-FFD - 2022 Test Confusion Matrix")
plt.tight_layout()
plt.show()

# ==========================================
# 8. FEATURE IMPORTANCE
# ==========================================

from xgboost import plot_importance

fig, ax = plt.subplots(figsize=(10, 8))

plot_importance(
    model,
    importance_type="gain",
    max_num_features=20,
    ax=ax
)

plt.title("AI-FFD - XGBoost Feature Importance")
plt.tight_layout()
plt.show()

# ==========================================
# 9. SAVE TRAINED MODEL
# ==========================================

import json

model.save_model("AI_FFD_XGBoost.json")

with open("AI_FFD_Config.json", "w") as f:
    json.dump({
        "features": features,
        "threshold": float(best_threshold),
        "test_year": 2022
    }, f, indent=4)

print("\nModel saved successfully!")