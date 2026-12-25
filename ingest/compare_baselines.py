"""Compare the full XGBoost model with two simple baselines on 2023 and 2024."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "training_era5.parquet"


def fit_predict(table, train, test, features):
    y = table.loc[train, "fire_next_day"]
    positives = int(y.sum())
    model = XGBClassifier(
        tree_method="hist", device="cuda", objective="binary:logistic",
        n_estimators=300, max_depth=4, learning_rate=0.03,
        min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=5, scale_pos_weight=math.sqrt((len(y) - positives) / positives),
        eval_metric="aucpr", random_state=42)
    model.fit(table.loc[train, features], y)
    model.get_booster().set_param({"device": "cpu"})
    return model.predict_proba(table.loc[test, features])[:, 1]


def main():
    table = pd.read_parquet(DATA).sort_values(["day", "cell_id"], ignore_index=True)
    year = (table["day"] + pd.Timedelta(days=1)).dt.year
    features = [c for c in table.columns if c not in ("day", "cell_id", "fire_next_day")]
    per_day = table["cell_id"].nunique()

    # Fire days in this cell up to and including day t (the label is day t+1)
    history = table.groupby("cell_id")["fire_next_day"].cumsum() - table["fire_next_day"]
    rng = np.random.default_rng(42)

    for test_year in (2023, 2024):
        train, test = year < test_year, year == test_year
        data = table.loc[test, ["day", "fire_next_day"]].copy()
        truth = data["fire_next_day"]
        total = int(truth.sum())
        scores = {
            "full model": fit_predict(table, train, test, features),
            "season + temperature": fit_predict(
                table, train, test, ["season_sin", "season_cos", "temp"]),
            "past fire history": history[test].to_numpy(),
        }
        print(f"\n=== Test {test_year}: {total} positives ===")
        print("model | PR-AUC / base rate | ROC-AUC | caught top 1% | 5% | 10%")
        tiebreak = rng.random(len(data))
        for name, score in scores.items():
            # Break ties randomly, so cell order cannot favour any model
            order = data.assign(s=score, r=tiebreak).sort_values(
                ["day", "s", "r"], ascending=[True, False, True])
            rank = order.groupby("day").cumcount().sort_index()
            caught = [int(truth[rank < math.ceil(share * per_day)].sum())
                      for share in (0.01, 0.05, 0.10)]
            lift = average_precision_score(truth, score) / truth.mean()
            print(f"{name} | {lift:.1f}x | {roc_auc_score(truth, score):.3f} | "
                  + " | ".join(f"{c}/{total}" for c in caught))


if __name__ == "__main__":
    main()
