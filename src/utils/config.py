# src/utils/config.py

import os

# ===========================
# 📁 CHEMINS DU PROJET
# ===========================

# Racine du projet
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))

# Dossiers data
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")

# Dossier des modèles
MODELS_DIR = os.path.join(BASE_DIR, "models")

# ===========================
# 📄 CHEMINS DES FICHIERS DE DONNÉES
# ===========================

# Données brutes
FLIGHTS_RAW_PATH = os.path.join(RAW_DATA_DIR, "flights_data.csv")
WEATHER_RAW_PATH = os.path.join(RAW_DATA_DIR, "weather_data.csv")
AIRPORTS_RAW_PATH = os.path.join(RAW_DATA_DIR, "airports_data.csv")

# Données transformées (à générer)
FLIGHTS_CLEAN_PATH = os.path.join(PROCESSED_DATA_DIR, "flights_clean.csv")
WEATHER_CLEAN_PATH = os.path.join(PROCESSED_DATA_DIR, "weather_clean.csv")
AIRPORTS_CLEAN_PATH = os.path.join(PROCESSED_DATA_DIR, "airports_clean.csv")

FLIGHTS_WEATHER_MERGED_PATH = os.path.join(PROCESSED_DATA_DIR, "flights_weather_merged.csv")
FLIGHTS_FULL_MERGED_PATH = os.path.join(PROCESSED_DATA_DIR, "flights_weather_airports_merged.csv")
FEATURES_FINAL_PATH = os.path.join(PROCESSED_DATA_DIR, "features_final.csv")


# ===========================
# 🤖 CHEMINS DES MODÈLES
# ===========================

CLASSIFICATION_MODEL_PATH = os.path.join(MODELS_DIR, "classification_model.pkl")
REGRESSION_MODEL_PATH = os.path.join(MODELS_DIR, "regression_model.pkl")
ENCODER_SCALER_PATH = os.path.join(MODELS_DIR, "encoder_scaler.pkl")

# ===========================
# ⚙️ PARAMÈTRES GLOBAUX
# ===========================

SEED = 42  # pour reproductibilité des modèles
TEST_SIZE = 0.2  # proportion du test set
THRESHOLD_LATE = 15  # seuil retard en minutes (classification)

# ===========================
# 🔧 PARAMÈTRES DU MODEL (modifiable en un seul endroit)
# ===========================

RANDOM_FOREST_PARAMS = {
    "n_estimators": 20,
    "max_depth": 15,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "random_state": SEED,
    "n_jobs": -1,
    "class_weight": "balanced_subsample",  # 💥 clé !
}

AVIATIONSTACK_API_KEY = os.getenv("AVIATIONSTACK_API_KEY", "d30291bacf4d6294241a06477ac266da")
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "c407f78a09e44804c496de8f7a8277d7")
