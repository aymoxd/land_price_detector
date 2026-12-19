from pathlib import Path
import json
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify

BASE = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE / "models"

app = Flask(__name__)
app.config["JSON_AS_ASCII"] = False

# Load model and metadata once at startup
MODEL = joblib.load(MODELS_DIR / "best_model.joblib")
with open(MODELS_DIR / "options.json", "r", encoding="utf-8") as f:
    OPTIONS = json.load(f)
with open(MODELS_DIR / "metrics.json", "r", encoding="utf-8") as f:
    METRICS = json.load(f)

REQUIRED = ["city", "neighborhood", "zone", "facing", "land_use", "street_width_m", "area_m2"]


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/options")
def get_options():
    return jsonify(OPTIONS)


@app.get("/api/metrics")
def get_metrics():
    return jsonify(METRICS)


@app.post("/api/predict")
def predict():
    data = request.get_json(silent=True) or {}
    missing = [k for k in REQUIRED if data.get(k) in (None, "", [])]
    if missing:
        return jsonify({"error": f"Champs manquants : {', '.join(missing)}"}), 400

    try:
        street_width = float(data["street_width_m"])
        area = float(data["area_m2"])
    except (TypeError, ValueError):
        return jsonify({"error": "La largeur de rue et la superficie doivent être des nombres."}), 400

    if area <= 0 or street_width <= 0:
        return jsonify({"error": "La superficie et la largeur de rue doivent être supérieures à 0."}), 400

    row = pd.DataFrame([{
        "city": str(data["city"]),
        "zone": str(data["zone"]),
        "neighborhood": str(data["neighborhood"]),
        "facing": str(data["facing"]),
        "land_use": str(data["land_use"]),
        "street_width_m": street_width,
        "area_m2": area,
    }])

    price_m2 = float(MODEL.predict(row)[0])
    total = price_m2 * area

    # confidence hint based on how many examples of this neighborhood exist
    city_info = OPTIONS["cities"].get(str(data["city"]), {})
    n_city = city_info.get("n", 0)
    n_neigh = 0
    for nb in city_info.get("neighborhoods", []):
        if nb["name"] == str(data["neighborhood"]):
            n_neigh = nb["n"]
            break

    if n_neigh >= 50:
        confidence = "high"
        confidence_note = f"Basé sur {n_neigh} annonces dans ce quartier."
    elif n_neigh >= 10:
        confidence = "medium"
        confidence_note = f"Basé sur {n_neigh} annonces dans ce quartier. L'estimation peut varier."
    elif n_neigh > 0:
        confidence = "low"
        confidence_note = f"Seulement {n_neigh} annonces dans ce quartier. À considérer comme une estimation approximative."
    else:
        confidence = "low"
        confidence_note = "Ce quartier était rare ou absent de l'entraînement. À considérer comme une estimation approximative."

    return jsonify({
        "price_per_m2": round(price_m2, 2),
        "total_price": round(total, 2),
        "currency": "SAR",
        "confidence": confidence,
        "confidence_note": confidence_note,
        "n_city": n_city,
        "n_neighborhood": n_neigh,
        "inputs": {
            "city": str(data["city"]),
            "neighborhood": str(data["neighborhood"]),
            "zone": str(data["zone"]),
            "facing": str(data["facing"]),
            "land_use": str(data["land_use"]),
            "street_width_m": street_width,
            "area_m2": area,
        }
    })


if __name__ == "__main__":
    print("Estimateur de prix foncier lancé sur http://127.0.0.1:5000")
    app.run(debug=True)
