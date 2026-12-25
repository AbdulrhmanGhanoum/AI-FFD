"""Tables and figures for the report. Reads files only; changes no model or database."""
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report_output"
table = pd.read_parquet(ROOT / "data" / "processed" / "training_2021_2026.parquet")
year = (table["day"] + pd.Timedelta(days=1)).dt.year
features = [c for c in table.columns if c not in ("day", "cell_id", "fire_next_day")]
per_day = table["cell_id"].nunique()
OUT.mkdir(exist_ok=True)


def save(frame, name, title):
    print(f"\n=== {title} ===\n{frame.to_string(index=False)}")
    frame.to_csv(OUT / name, index=False, sep=";", decimal=",", encoding="utf-8-sig")


def figure(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=200)
    plt.close()


# 1. Dataset
counts = table.groupby(year)["fire_next_day"].agg(["size", "sum"]).reset_index()
counts.columns = ["Yıl", "Satır sayısı", "Yangınlı hücre-gün"]
save(counts, "tablo_veri.csv", "Data per year")

# 2. Each year tested by a model trained only on earlier years
results = []
for test_year in (2023, 2024, 2025, 2026):
    train, test = year < test_year, year == test_year
    y = table.loc[train, "fire_next_day"]
    model = XGBClassifier(
        tree_method="hist", device="cuda", n_estimators=300, max_depth=4,
        learning_rate=0.03, min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=5, scale_pos_weight=math.sqrt((len(y) - y.sum()) / y.sum()),
        random_state=42)
    model.fit(table.loc[train, features], y)
    model.get_booster().set_param({"device": "cpu"})
    data = table.loc[test, ["day", "fire_next_day"]].copy()
    data["p"] = model.predict_proba(table.loc[test, features])[:, 1]
    truth = data["fire_next_day"]
    rank = data.groupby("day")["p"].rank(ascending=False, method="first")
    row = {"Test yılı": test_year, "Eğitim pozitif": int(y.sum()),
           "Test pozitif": int(truth.sum()),
           "ROC-AUC": round(roc_auc_score(truth, data["p"]), 3),
           "PR-AUC / taban oran": round(average_precision_score(truth, data["p"]) / truth.mean(), 1)}
    for share in (0.01, 0.05, 0.10):
        hits = int(truth[rank <= math.ceil(share * per_day)].sum())
        row[f"İlk %{share * 100:.0f} (%)"] = round(100 * hits / truth.sum(), 1)
    results.append(row)
results = pd.DataFrame(results)
save(results, "tablo_test.csv", "Year-by-year test results")

ax = results.set_index("Test yılı")[["İlk %1 (%)", "İlk %5 (%)", "İlk %10 (%)"]].plot.bar(
    figsize=(8, 4.5), rot=0)
ax.set_ylabel("Yakalanan yangınlı hücre-gün (%)")
figure("sekil_test.png")

# 3. What the new 2021-2026 model uses
new = XGBClassifier()
new.load_model(ROOT / "models" / "xgb_2026.json")
gain = pd.DataFrame({"Özellik": features, "Önem": new.feature_importances_.round(3)})
gain = gain.sort_values("Önem", ascending=False)
save(gain, "tablo_onem.csv", "Feature importance, 2021-2026 model")
gain.head(10).iloc[::-1].plot.barh(x="Özellik", y="Önem", legend=False, figsize=(7, 4.5))
plt.xlabel("Göreli önem (kazanç)")
figure("sekil_onem.png")

print("\nSaved in", OUT)
