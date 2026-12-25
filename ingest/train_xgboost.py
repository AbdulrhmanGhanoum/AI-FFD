"""Walk-forward XGBoost evaluation: train on earlier years, test on the next one."""
import math
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "training_era5.parquet"
MODELS = ROOT / "models"


def main():
    table = pd.read_parquet(DATA)
    year = (table["day"] + pd.Timedelta(days=1)).dt.year
    features = [c for c in table.columns if c not in ("day", "cell_id", "fire_next_day")]
    per_day = table["cell_id"].nunique()
    MODELS.mkdir(exist_ok=True)

    for test_year in (2023, 2024, 2025):
        train = year < test_year
        test = table.loc[year == test_year, ["day", "fire_next_day"]].copy()
        y = table.loc[train, "fire_next_day"]
        positives = int(y.sum())

        # Fixed settings, so no test year is used for tuning
        model = XGBClassifier(
            tree_method="hist", device="cuda", objective="binary:logistic",
            n_estimators=300, max_depth=4, learning_rate=0.03,
            min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
            reg_lambda=5, scale_pos_weight=math.sqrt((len(y) - positives) / positives),
            eval_metric="aucpr", random_state=42)
        model.fit(table.loc[train, features], y)
        model.get_booster().set_param({"device": "cpu"})
        test["p"] = model.predict_proba(table.loc[year == test_year, features])[:, 1]

        truth, score = test["fire_next_day"], test["p"]
        total = int(truth.sum())
        ap = average_precision_score(truth, score)
        print(f"\n=== Test {test_year} (train: earlier years, {positives} positives) ===")
        print(f"Test positives: {total}  Base rate: {truth.mean():.6f}")
        print(f"PR-AUC: {ap:.5f} ({ap / truth.mean():.1f}x base rate)  "
              f"ROC-AUC: {roc_auc_score(truth, score):.3f}")

        rank = test.groupby("day")["p"].rank(ascending=False, method="first")
        for share in (0.01, 0.05, 0.10):
            k = math.ceil(share * per_day)
            flagged = rank <= k
            hits = int(truth[flagged].sum())
            print(f"Top {share:.0%} of cells each day ({k}): caught {hits}/{total} "
                  f"({hits / total:.0%}), precision {hits / flagged.sum():.5f}")

        model.save_model(MODELS / f"xgb_test{test_year}.json")

        if test_year == 2025:
            gain = pd.Series(model.feature_importances_, index=features)
            print("\nMost important features:")
            print(gain.sort_values(ascending=False).head(8).to_string())


if __name__ == "__main__":
    main()
