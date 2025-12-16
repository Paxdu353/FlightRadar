# app.py

import joblib
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS   # 👈

from src.utils.config import CLASSIFICATION_MODEL_PATH  # si tu l'as dans ton config.py

# --------- 1. Charger le modèle au démarrage ---------
model = joblib.load(CLASSIFICATION_MODEL_PATH)

# Si tu veux utiliser un seuil custom :
BEST_THRESHOLD = 0.20  # ou celui que tu as trouvé, ex: 0.436

app = Flask(__name__)
CORS(app)


# --------- 2. Route de test ---------
@app.route("/ping", methods=["GET"])
def ping():
    return jsonify({"status": "ok"})


# --------- 3. Route de prédiction ---------
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    # On s'assure qu'on a bien toutes les features nécessaires
    expected_features = [
        "airline",
        "origin",
        "dest",
        "dep_hour",
        "day_of_week",
        "month",
        "distance",
        "temperature_celsius",
        "wind_speed_knots",
        "visibility_km",
        "turbulence_level",
    ]

    missing = [f for f in expected_features if f not in data]
    if missing:
        return jsonify({"error": f"Champs manquants : {missing}"}), 400

    # Construire un DataFrame avec UNE seule ligne
    X_input = pd.DataFrame([{
        "airline": data["airline"],
        "origin": data["origin"],
        "dest": data["dest"],
        "dep_hour": data["dep_hour"],
        "day_of_week": data["day_of_week"],
        "month": data["month"],
        "distance": data["distance"],
        "temperature_celsius": data["temperature_celsius"],
        "wind_speed_knots": data["wind_speed_knots"],
        "visibility_km": data["visibility_km"],
        "turbulence_level": data["turbulence_level"],
    }])

    # Le pipeline s'occupe du préprocessing
    proba = model.predict_proba(X_input)[0, 1]  # proba is_late=1
    is_late = int(proba > BEST_THRESHOLD)

    return jsonify({
        "is_late_pred": is_late,
        "late_probability": float(proba),
        "threshold_used": BEST_THRESHOLD
    })


if __name__ == "__main__":
    # Dev uniquement (en prod tu utiliseras gunicorn/uwsgi)
    app.run(host="0.0.0.0", port=8000, debug=True)
