import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay
)

# ==========================================
# 1. LOAD DATASET
# ==========================================

positive = pd.read_csv("/content/positives.csv")
negative = pd.read_csv("/content/negatives.csv")

positive["target"] = 1
negative["target"] = 0

df = pd.concat(
    [positive, negative],
    ignore_index=True
)

df["time"] = pd.to_datetime(df["time"])

print("Raw dataset:", df.shape)

# ==========================================
# 2. DATA PREPROCESSING
# ==========================================

groups = ["target", "sample"]

df = df.sort_values(groups + ["time"])

df["end_date"] = df.groupby(
    groups
)["time"].transform("max")

# Use seven days before the sample end date
history = df[
    (df["time"] < df["end_date"]) &
    (df["time"] >= df["end_date"] -
     pd.Timedelta(days=7))
].copy()

# Exclude samples with earlier ignitions
bad = history.groupby(groups)[
    "ignition_points"
].transform(
    lambda x: (x.fillna(0) > 0).any()
)

history = history[~bad].copy()

# ==========================================
# 3. FEATURE ENGINEERING
# ==========================================

dynamic = [
    "t2m",
    "rh",
    "wind_speed",
    "tp",
    "ndvi",
    "smi",
    "sp",
    "ssrd",
    "lst_day",
    "lst_night",
    "lai"
]

static = [
    "dem",
    "slope",
    "aspect",
    "lc_forest",
    "lc_grassland",
    "lc_shrubland",
    "roads_distance",
    "population"
]

keys = ["target", "sample", "end_date"]

agg = {
    col: ["mean", "min", "max", "std"]
    for col in dynamic
}

agg["tp"] = ["mean", "max", "sum"]

for col in static:
    agg[col] = ["mean"]

data = history.groupby(keys).agg(agg)

data.columns = [
    "_".join(col) for col in data.columns
]

data = data.reset_index()

features = [
    c for c in data.columns
    if c not in keys
]

data = data.replace(
    [np.inf, -np.inf], np.nan
)

print("\nPrepared samples:", len(data))
print("Total features:", len(features))

print("\nClass distribution:")
print(data["target"].value_counts())

# ==========================================
# 4. CHRONOLOGICAL DATASET SPLIT
# ==========================================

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
# 5. HANDLE MISSING VALUES
# ==========================================

imputer = SimpleImputer(
    strategy="median",
    keep_empty_features=True
)

# Fit ONLY on training data
X_train = pd.DataFrame(
    imputer.fit_transform(X_train),
    columns=features
)

X_val = pd.DataFrame(
    imputer.transform(X_val),
    columns=features
)

X_test = pd.DataFrame(
    imputer.transform(X_test),
    columns=features
)

print("\nMissing value preprocessing complete.")

# ==========================================
# 6. RANDOM FOREST OPTIMIZATION
# ==========================================

best_ap = -1
best_params = None
model = None

for depth in [10, 20, None]:
    for weight in [None, "balanced"]:
        for min_leaf in [2, 5, 10]:

            candidate = RandomForestClassifier(
                n_estimators=300,
                max_depth=depth,
                min_samples_leaf=min_leaf,
                min_samples_split=5,
                max_features="sqrt",
                class_weight=weight,
                bootstrap=True,
                random_state=42,
                n_jobs=-1
            )

            candidate.fit(X_train, y_train)

            scores = candidate.predict_proba(
                X_val
            )[:, 1]

            ap = average_precision_score(
                y_val, scores
            )

            print(
                f"Depth={depth} | "
                f"Weight={weight} | "
                f"Min Leaf={min_leaf} | "
                f"AP={ap:.4f}"
            )

            if ap > best_ap:

                best_ap = ap
                model = candidate

                best_params = {
                    "n_estimators": 300,
                    "max_depth": depth,
                    "class_weight": weight,
                    "min_samples_leaf": min_leaf
                }

print("\nBest parameters:", best_params)
print("Best validation AP:", best_ap)

# ==========================================
# 7. THRESHOLD OPTIMIZATION
# ==========================================

val_prob = model.predict_proba(X_val)[:, 1]

thresholds = np.arange(0.01, 1, 0.01)

results = []

for threshold in thresholds:

    pred = (val_prob >= threshold).astype(int)

    results.append({
        "Threshold": threshold,

        "Precision": precision_score(
            y_val, pred, zero_division=0
        ),

        "Recall": recall_score(
            y_val, pred, zero_division=0
        ),

        "F1": f1_score(
            y_val, pred, zero_division=0
        ),

        "F1.5": fbeta_score(
            y_val, pred,
            beta=1.5,
            zero_division=0
        ),

        "F2": fbeta_score(
            y_val, pred,
            beta=2,
            zero_division=0
        )
    })

results = pd.DataFrame(results)

best = results.loc[results["F1.5"].idxmax()]

best_threshold = float(best["Threshold"])

print("\nBest validation configurations:")

print(
    results.sort_values(
        "F1.5", ascending=False
    ).head(10).to_string(index=False)
)

print("\nSelected threshold:", best_threshold)

# ==========================================
# 8. FINAL PERFORMANCE EVALUATION
# ==========================================

prob = model.predict_proba(X_test)[:, 1]

pred = (prob >= best_threshold).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test,
    pred,
    labels=[0, 1]
).ravel()

accuracy = accuracy_score(y_test, pred)

precision = precision_score(
    y_test, pred, zero_division=0
)

recall = recall_score(
    y_test, pred, zero_division=0
)

f1 = f1_score(y_test, pred)

ap = average_precision_score(y_test, prob)

auc = roc_auc_score(y_test, prob)

false_alarm_rate = fp / (fp + tn)

print("\n========== RANDOM FOREST RESULTS ==========")

print(f"Threshold:         {best_threshold:.2f}")
print(f"Test samples:      {len(y_test)}")
print(f"Accuracy:          {accuracy:.2%}")
print(f"Precision:         {precision:.2%}")
print(f"Recall:            {recall:.2%}")
print(f"F1 Score:          {f1:.4f}")
print(f"Average Precision: {ap:.4f}")
print(f"AP Baseline:       {y_test.mean():.4f}")
print(f"ROC-AUC:           {auc:.4f}")
print(f"False Alarm Rate:  {false_alarm_rate:.2%}")

print("\nCorrectly predicted fires:", tp)
print("Missed fires:", fn)
print("False alarms:", fp)
print("Correctly predicted no-fire:", tn)

# ==========================================
# 9. CONFUSION MATRIX
# ==========================================

ConfusionMatrixDisplay.from_predictions(
    y_test,
    pred,
    labels=[0, 1],
    display_labels=["No Fire", "Fire"],
    cmap="Blues"
)

plt.title("AI-FFD - Random Forest 2022 Confusion Matrix")
plt.tight_layout()
plt.savefig("RF_confusion_matrix.png", dpi=300)
plt.show()

# ==========================================
# 10. FEATURE IMPORTANCE
# ==========================================

importance = pd.Series(
    model.feature_importances_,
    index=features
).sort_values(ascending=False)

top_features = importance.head(15).sort_values()

plt.figure(figsize=(12, 8))

bars = plt.barh(
    top_features.index,
    top_features.values
)

plt.bar_label(bars, fmt="%.4f", padding=4)

plt.xlabel("Feature Importance")
plt.ylabel("Features")
plt.title("AI-FFD - Random Forest Feature Importance")

plt.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig("RF_feature_importance.png", dpi=300)
plt.show()

# ==========================================
# 11. PRECISION-RECALL CURVE
# ==========================================

PrecisionRecallDisplay.from_predictions(
    y_test,
    prob,
    name="Random Forest"
)

plt.axhline(
    y_test.mean(),
    linestyle="--",
    label="Random baseline"
)

plt.title("AI-FFD - Random Forest Precision Recall Curve")
plt.legend()
plt.tight_layout()
plt.savefig("RF_precision_recall.png", dpi=300)
plt.show()

# ==========================================
# 12. ROC CURVE
# ==========================================

RocCurveDisplay.from_predictions(
    y_test,
    prob,
    name="Random Forest"
)

plt.plot(
    [0, 1], [0, 1],
    linestyle="--",
    label="Random baseline"
)

plt.title("AI-FFD - Random Forest ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig("RF_roc_curve.png", dpi=300)
plt.show()

# ==========================================
# 13. VALIDATION THRESHOLD COMPARISON
# ==========================================

plt.figure(figsize=(10, 6))

plt.plot(
    results["Threshold"],
    results["Precision"],
    label="Precision"
)

plt.plot(
    results["Threshold"],
    results["Recall"],
    label="Recall"
)

plt.plot(
    results["Threshold"],
    results["F1"],
    label="F1 Score"
)

plt.plot(
    results["Threshold"],
    results["F1.5"],
    label="F1.5 Score"
)

plt.axvline(
    best_threshold,
    linestyle="--",
    label="Selected Threshold"
)

plt.xlabel("Classification Threshold")
plt.ylabel("Score")

plt.title("AI-FFD - Random Forest Threshold Optimization")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("RF_threshold_comparison.png", dpi=300)
plt.show()

# ==========================================
# 14. SAVE MODEL AND CONFIGURATION
# ==========================================

joblib.dump(
    model,
    "AI_FFD_RandomForest.joblib"
)

joblib.dump(
    imputer,
    "AI_FFD_RF_Imputer.joblib"
)

with open("AI_FFD_RF_Config.json", "w") as f:

    json.dump({
        "algorithm": "Random Forest",
        "features": features,
        "threshold": best_threshold,
        "test_year": 2022,
        "best_parameters": best_params,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(auc),
        "average_precision": float(ap),
        "false_alarm_rate": float(false_alarm_rate)
    }, f, indent=4)

results.to_csv(
    "RF_threshold_results.csv",
    index=False
)

print("\nRandom Forest model, results and graphs saved!")