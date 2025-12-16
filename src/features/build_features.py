# src/features/build_features.py

import os
import pandas as pd

from src.utils.config import (
    FLIGHTS_WEATHER_MERGED_PATH,
    FEATURES_FINAL_PATH,
    THRESHOLD_LATE,
)


def build_features() -> pd.DataFrame:
    """
    Construit le dataset final pour le machine learning à partir du merge vols + météo.

    - Charge flights_weather_merged.csv
    - Crée des features temporelles (heure de départ, jour de semaine, mois)
    - Crée les cibles :
        * is_late (classification binaire)
        * delay_minutes (régression)
    - Ne garde que les colonnes utiles pour l'entraînement
    - Sauvegarde features_final.csv dans data/processed/
    """

    print("[INFO] Construction des features...")

    df = pd.read_csv(FLIGHTS_WEATHER_MERGED_PATH, parse_dates=["fl_date"])

    # ================
    # 🕒 Features temporelles
    # ================
    # Heure de départ prévue (CRS_DEP_TIME est de type HHMM, ex: 1345)
    if "crs_dep_time" in df.columns:
        # On convertit en entier au cas où
        df["crs_dep_time"] = pd.to_numeric(df["crs_dep_time"], errors="coerce")
        df["dep_hour"] = (df["crs_dep_time"] // 100).astype("Int64")
    else:
        df["dep_hour"] = pd.NA

    # Jour de la semaine et mois
    df["day_of_week"] = df["fl_date"].dt.dayofweek  # 0 = lundi, 6 = dimanche
    df["month"] = df["fl_date"].dt.month

    # ================
    # 🎯 Cibles (targets)
    # ================
    # Cible classification : avion en retard ou non
    # is_late = 1 si ARR_DELAY > THRESHOLD_LATE, sinon 0
    df["is_late"] = (df["arr_delay"] > THRESHOLD_LATE).astype(int)

    # Cible régression : minutes de retard effectif (on coupe à 0 si avance)
    df["delay_minutes"] = df["arr_delay"].clip(lower=0)

    # ================
    # 🧹 Sélection des colonnes utiles
    # ================
    feature_cols = [
        "airline",              # compagnie
        "origin",               # aéroport départ
        "dest",                 # aéroport arrivée
        "dep_hour",             # heure de départ
        "day_of_week",          # jour de semaine
        "month",                # mois
        "distance",             # distance du vol
        "temperature_celsius",  # météo
        "wind_speed_knots",
        "visibility_km",
        "turbulence_level",
    ]

    target_cols = [
        "is_late",       # pour classification
    ]

    # On garde seulement ce qui existe vraiment dans le DF
    existing_features = [c for c in feature_cols if c in df.columns]
    existing_targets = [c for c in target_cols if c in df.columns]

    final_cols = existing_features + existing_targets
    df_final = df[final_cols].copy()

    print(f"[INFO] Colonnes features utilisées : {existing_features}")
    print(f"[INFO] Colonnes cibles utilisées   : {existing_targets}")
    print(f"[INFO] Shape features_final : {df_final.shape}")

    # ================
    # 💾 Sauvegarde
    # ================
    os.makedirs(os.path.dirname(FEATURES_FINAL_PATH), exist_ok=True)
    df_final.to_csv(FEATURES_FINAL_PATH, index=False)
    print(f"[INFO] Dataset final sauvegardé dans : {FEATURES_FINAL_PATH}")

    return df_final


if __name__ == "__main__":
    build_features()
