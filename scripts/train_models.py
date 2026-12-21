"""
train_models.py  -  STEP 2: train 3 models, compare them with R2, save the best one

The 3 models:
  1. Linear Regression        (simple baseline, like TP1)
  2. Decision Tree Regressor  (like TP2, but for numbers instead of classes)
  3. Random Forest Regressor  (many trees, the average of their answers)

What this script does:
  1. Reads the clean data           (data/clean/land_clean.csv)
  2. Chooses the inputs (X) and the output (y)
  3. Splits the data: 70% train / 30% test
  4. Builds the models (with the text -> numbers conversion inside)
  5. Chooses the best depth for the decision tree
  6. Trains the 3 models and compares them (R2, MAE, RMSE, cross-validation)
  7. Makes the figures for the report
  8. Saves the best model, the metrics and the options for the web app

Run it from the project folder (after clean_data.py):
    python scripts/train_models.py
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # save the figures in files (no window)
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# --------------------------------------------------
# 0. Paths and settings
# --------------------------------------------------
BASE = Path(__file__).resolve().parent.parent
CLEAN_FILE = BASE / "data" / "clean" / "land_clean.csv"
MODELS_DIR = BASE / "models"
FIG_DIR = BASE / "reports" / "figures"
MODELS_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42            # same random numbers every time -> same results every time
TEST_SIZE = 0.30     # 70% train / 30% test (as in the TPs)

# --------------------------------------------------
# 1. Read the clean data
# --------------------------------------------------
data = pd.read_csv(CLEAN_FILE)
print("1) Data loaded:", data.shape)

# --------------------------------------------------
# 2. Choose the inputs (X) and the output (y)
# --------------------------------------------------
text_columns = ["city", "zone", "neighborhood", "facing", "land_use"]   # words
number_columns = ["street_width_m", "area_m2"]                          # numbers

X = data[text_columns + number_columns]     # inputs: what we know about the land
y = data["price_per_m2"]                    # output: the price of 1 m2 (MAD)

# --------------------------------------------------
# 3. Split the data: train (70%) and test (30%)
# --------------------------------------------------
# The models learn on the TRAIN part.
# We measure them on the TEST part, which they never saw. All 3 models use the SAME split.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=SEED)
print(f"3) Train: {len(X_train)} rows | Test: {len(X_test)} rows")


# --------------------------------------------------
# 4. A function that builds a full model
# --------------------------------------------------
# A model cannot read words like "Rabat". So we first change each word column
# into 0/1 columns (this is called "One-Hot Encoding"):
#     city = "Rabat"  ->  city_Rabat = 1, city_Fès = 0, ...
# The "Pipeline" puts the two steps together: (1) words -> numbers, (2) the model.
# handle_unknown="ignore": if the app receives a neighborhood never seen in training,
# it will not crash (all its 0/1 columns become 0).
def build_model(regressor):
    words_to_numbers = ColumnTransformer(
        [("words", OneHotEncoder(handle_unknown="ignore"), text_columns)],
        remainder="passthrough")            # the number columns are kept as they are
    return Pipeline([("prepare", words_to_numbers), ("model", regressor)])


# --------------------------------------------------
# 5. Choose the best depth for the decision tree
# --------------------------------------------------
# A tree that is too deep "learns by heart" the train data (overfitting):
# very good on train, bad on test. A tree that is too small is too simple.
# We test several depths with cross-validation, using ONLY the train data.
cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
depths = list(range(2, 31))
depth_scores = []
for depth in depths:
    tree = build_model(DecisionTreeRegressor(max_depth=depth, random_state=SEED))
    depth_scores.append(cross_val_score(tree, X_train, y_train, cv=cv, scoring="r2").mean())
best_depth = depths[int(np.argmax(depth_scores))]
print(f"5) Best depth for the decision tree: {best_depth} (CV R2 = {max(depth_scores):.3f})")

plt.figure(figsize=(7, 4))
plt.plot(depths, depth_scores, marker="o")
plt.axvline(best_depth, color="red", linestyle="--", label=f"best depth = {best_depth}")
plt.xlabel("max_depth of the tree")
plt.ylabel("R2 (cross-validation, train data)")
plt.title("Decision Tree: choosing the depth")
plt.legend(); plt.grid(True); plt.tight_layout()
plt.savefig(FIG_DIR / "tree_depth_curve.png", dpi=130); plt.close()


# --------------------------------------------------
# 6. Train the 3 models and compare them
# --------------------------------------------------
models = {
    "Linear Regression": build_model(LinearRegression()),
    "Decision Tree": build_model(DecisionTreeRegressor(max_depth=best_depth, random_state=SEED)),
    "Random Forest": build_model(RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1)),
}

results = []
predictions = {}
for name, model in models.items():
    # (a) cross-validation on the train data: a more stable score than one split
    cv_r2 = cross_val_score(model, X_train, y_train, cv=cv, scoring="r2").mean()
    # (b) train the model, then predict the test data
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    predictions[name] = y_pred
    results.append({
        "Model": name,
        "R2 train": r2_score(y_train, model.predict(X_train)),
        "R2 test": r2_score(y_test, y_pred),          # THE main score (like TP1)
        "R2 cross-val": cv_r2,
        "MAE (MAD/m2)": mean_absolute_error(y_test, y_pred),                  # average error
        "RMSE (MAD/m2)": np.sqrt(mean_squared_error(y_test, y_pred)),         # error, big mistakes count more
    })

table = pd.DataFrame(results).set_index("Model").round(3)
print("\n6) MODEL COMPARISON")
print(table.to_string())

# The best model = the best R2 in cross-validation (more stable than a single test split).
best_name = table["R2 cross-val"].idxmax()
best_model = models[best_name]
print(f"\nBEST MODEL: {best_name}  (R2 test = {table.loc[best_name, 'R2 test']:.3f})")

gap = table.loc[best_name, "R2 train"] - table.loc[best_name, "R2 test"]
if gap > 0.25:
    print(f"Warning: R2 train is much higher than R2 test (gap {gap:.2f}): the model overfits a bit.")


# --------------------------------------------------
# 7. Figures for the report
# --------------------------------------------------
# 7a. R2 of the 3 models
ax = table[["R2 train", "R2 test", "R2 cross-val"]].plot(kind="bar", figsize=(8, 5), ylim=(0, 1.05))
ax.set_title("R2 of the 3 models"); ax.set_ylabel("R2"); ax.grid(axis="y")
plt.xticks(rotation=0); plt.tight_layout()
plt.savefig(FIG_DIR / "model_comparison_r2.png", dpi=130); plt.close()

# 7b. Real price vs predicted price (points near the red line = good predictions)
y_best = predictions[best_name]
plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_best, alpha=0.4, color="blue")
limit = [0, max(y_test.max(), y_best.max())]
plt.plot(limit, limit, color="red", label="perfect prediction")
plt.xlabel("Real price (MAD/m2)"); plt.ylabel("Predicted price (MAD/m2)")
plt.title(f"{best_name}: real vs predicted (test data)")
plt.legend(); plt.grid(True); plt.tight_layout()
plt.savefig(FIG_DIR / "real_vs_predicted.png", dpi=130); plt.close()

# 7c. Which inputs are the most important? (only for the Random Forest)
forest = models["Random Forest"]
names = forest.named_steps["prepare"].get_feature_names_out()     # e.g. "words__city_Rabat"
importance = forest.named_steps["model"].feature_importances_
grouped = {}                                                      # sum the 0/1 columns of the same input
for n, imp in zip(names, importance):
    n = n.split("__", 1)[1]
    column = next((c for c in text_columns if n.startswith(c + "_")), n)
    grouped[column] = grouped.get(column, 0) + imp
grouped = pd.Series(grouped).sort_values()
plt.figure(figsize=(7, 4))
grouped.plot(kind="barh", color="green")
plt.title("Random Forest: importance of each input"); plt.xlabel("importance")
plt.tight_layout(); plt.savefig(FIG_DIR / "feature_importance.png", dpi=130); plt.close()
print("\nImportance of the inputs:\n", grouped.sort_values(ascending=False).round(3).to_string())

# 7d. The decision tree (only the first 3 levels, as in TP2)
tree_pipeline = models["Decision Tree"]
tree_names = [n.split("__", 1)[1] for n in tree_pipeline.named_steps["prepare"].get_feature_names_out()]
plt.figure(figsize=(22, 9))
plot_tree(tree_pipeline.named_steps["model"], max_depth=3, feature_names=tree_names, filled=True, fontsize=8)
plt.savefig(FIG_DIR / "decision_tree.png", dpi=110); plt.close()
print("7) Figures saved in:", FIG_DIR)


# --------------------------------------------------
# 8. Save everything the web app needs
# --------------------------------------------------
# 8a. The best model. Then we retrain it on ALL the data (train + test):
#     more data = a slightly better model. The scores above stay the honest ones.
final_model = build_model(best_model.named_steps["model"].__class__(**best_model.named_steps["model"].get_params()))
final_model.fit(X, y)
joblib.dump(final_model, MODELS_DIR / "best_model.joblib", compress=3)   # compress: smaller file

# 8b. The scores (the app shows them on the "About" page)
metrics = {
    "best_model": best_name,
    "tree_depth": int(best_depth),
    "n_rows": int(len(data)),
    "scores": table.reset_index().to_dict(orient="records"),
}
with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)

# 8c. The lists for the drop-down menus of the app: city -> its neighborhoods
#     "n" = how many examples we have. A neighborhood with few examples = less reliable prediction.
cities = {}
for city, group in data.groupby("city"):
    counts = group["neighborhood"].value_counts()
    cities[city] = {"n": int(len(group)),
                    "neighborhoods": [{"name": n, "n": int(c)} for n, c in counts.items()]}
options = {
    "cities": dict(sorted(cities.items(), key=lambda kv: -kv[1]["n"])),   # biggest city first
    "zone": sorted(data["zone"].unique()),
    "facing": sorted(data["facing"].unique()),
    "land_use": sorted(data["land_use"].unique()),
    "street_width_m": {"min": float(data["street_width_m"].min()), "max": float(data["street_width_m"].max()),
                       "median": float(data["street_width_m"].median())},
    "area_m2": {"min": float(data["area_m2"].min()), "max": float(data["area_m2"].max()),
                "median": float(data["area_m2"].median())},
}
with open(MODELS_DIR / "options.json", "w", encoding="utf-8") as f:
    json.dump(options, f, ensure_ascii=False, indent=2)
print(f"8) Saved in {MODELS_DIR}: best_model.joblib, metrics.json, options.json")


# --------------------------------------------------
# 9. Test: predict the price of a NEW land (like the new flower in TP2)
# --------------------------------------------------
new_land = pd.DataFrame([{
    "city": "Casablanca", "zone": "Casablanca Centre", "neighborhood": "Maârif",
    "facing": "Nord", "land_use": "Résidentiel", "street_width_m": 20, "area_m2": 600}])
price_m2 = final_model.predict(new_land)[0]
print(f"\n9) New land: 600 m2 in Maârif, Casablanca -> {price_m2:,.0f} MAD/m2  "
      f"= {price_m2 * 600:,.0f} MAD in total")
