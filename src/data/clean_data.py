# src/data/clean_data.py

import os
import pandas as pd

from src.data.load_data import (
    load_flights,
    load_weather,
    load_airports,
)
from src.utils.config import (
    PROCESSED_DATA_DIR,
    FLIGHTS_CLEAN_PATH,
    WEATHER_CLEAN_PATH,
    AIRPORTS_CLEAN_PATH
)


def _ensure_processed_dir() -> None:
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)


# ==========================
# 🔹 NETTOYAGE DES VOLS
# ==========================

def clean_flights() -> pd.DataFrame:
    """
    Nettoie le dataset des vols et le sauvegarde dans data/processed/flights_clean.csv

    Colonnes conservées :
    ['FL_DATE', 'AIRLINE', 'FL_NUMBER', 'ORIGIN', 'DEST',
     'CRS_DEP_TIME', 'DEP_DELAY', 'ARR_DELAY', 'DISTANCE']
    """

    print("[INFO] Nettoyage du dataset vols...")

    df = load_flights()

    # Normaliser noms de colonnes
    df.columns = [c.strip().lower() for c in df.columns]

    # Colonnes utiles uniquement
    cols_keep = [
        "fl_date",
        "airline",
        "fl_number",
        "origin",
        "dest",
        "crs_dep_time",
        "dep_delay",
        "arr_delay",
        "distance"
    ]

    cols_final = [c for c in cols_keep if c in df.columns]
    df = df[cols_final]
    print(f"[INFO] Colonnes conservées : {cols_final}")

    # Convertir en numérique
    for col in ["dep_delay", "arr_delay", "distance", "crs_dep_time"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Supprimer lignes sans infos essentielles
    required = ["origin", "dest", "arr_delay", "fl_date"]
    required = [c for c in required if c in df.columns]

    before = df.shape[0]
    df = df.dropna(subset=required)
    print(f"[INFO] Lignes sans {required} supprimées : {before - df.shape[0]}")

    # Parse FL_DATE en datetime
    if "fl_date" in df.columns:
        df["fl_date"] = pd.to_datetime(df["fl_date"], errors="coerce")
        before = df.shape[0]
        df = df.dropna(subset=["fl_date"])
        print(f"[INFO] Dates invalides supprimées : {before - df.shape[0]}")

    # Nettoyage des retards extrêmes
    before = df.shape[0]
    df = df[df["arr_delay"].between(-2000, 2000)]
    print(f"[INFO] Lignes avec arr_delay extrême supprimées : {before - df.shape[0]}")

    # Reset index
    df = df.reset_index(drop=True)

    # Sauvegarde
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    df.to_csv(FLIGHTS_CLEAN_PATH, index=False)
    print(f"[INFO] Vols nettoyés sauvegardés dans : {FLIGHTS_CLEAN_PATH}")

    print(f"[INFO] Shape finale flights_clean : {df.shape[0]} lignes, {df.shape[1]} colonnes")

    return df




# ==========================
# 🔹 NETTOYAGE MÉTÉO (BASIQUE, GÉNÉRIQUE)
# ==========================

def clean_weather() -> pd.DataFrame:
    """
    Nettoie le dataset météo et le sauvegarde dans data/processed/weather_clean.csv

    Hypothèses sur le CSV brut :
    Colonnes d'origine :
    ['Date', 'Time', 'Departure_Airport',
     'Temperature_Celsius', 'Wind_Speed_knots',
     'Visibility_km', 'Turbulence_Level']

    Après clean :
    - 'date' (datetime)
    - 'time' (string HH:MM)
    - 'origin' (code IATA, ex: 'ATL')
    - 'temperature_celsius'
    - 'wind_speed_knots'
    - 'visibility_km'
    - 'turbulence_level'
    - 'datetime' (datetime complète date + time)
    """

    print("[INFO] Nettoyage du dataset météo...")

    df = load_weather()
    df.columns = [c.strip().lower() for c in df.columns]

    # Colonnes attendues
    cols_keep = [
        "date",
        "time",
        "departure_airport",
        "temperature_celsius",
        "wind_speed_knots",
        "visibility_km",
        "turbulence_level",
    ]
    cols_final = [c for c in cols_keep if c in df.columns]
    df = df[cols_final]
    print(f"[INFO] Colonnes conservées pour météo : {cols_final}")

    # Créer la colonne origin (IATA) à partir de departure_airport
    if "departure_airport" in df.columns:
        # Ex: "ATL Airport" -> "ATL"
        df["origin"] = df["departure_airport"].astype(str).str.strip().str[:3].str.upper()
    else:
        raise ValueError("[ERROR] Colonne 'departure_airport' manquante dans le dataset météo.")

    # Nettoyage minimal : on supprime les lignes sans date / time / origin
    required = ["date", "time", "origin"]
    before = df.shape[0]
    df = df.dropna(subset=required)
    print(f"[INFO] Lignes sans {required} supprimées : {before - df.shape[0]}")

    # Parsing de la date
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    before = df.shape[0]
    df = df.dropna(subset=["date"])
    print(f"[INFO] Dates invalides supprimées (météo) : {before - df.shape[0]}")

    # Créer une datetime complète (date + time)
    df["time_str"] = df["time"].astype(str).str.strip()
    df["datetime"] = pd.to_datetime(
        df["date"].dt.strftime("%Y-%m-%d") + " " + df["time_str"],
        errors="coerce"
    )
    print("[INFO] Colonne 'datetime' créée pour la météo")

    # Conversion en numérique des colonnes météo
    for col in ["temperature_celsius", "wind_speed_knots", "visibility_km"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    before = df.shape[0]
    df = df.dropna(subset=["temperature_celsius", "wind_speed_knots", "visibility_km"])
    print(f"[INFO] Lignes avec valeurs météo manquantes supprimées : {before - df.shape[0]}")

    # Reset index
    df = df.reset_index(drop=True)

    # Sauvegarde
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    df.to_csv(WEATHER_CLEAN_PATH, index=False)
    print(f"[INFO] Météo nettoyée sauvegardée dans : {WEATHER_CLEAN_PATH}")
    print(f"[INFO] Shape finale weather_clean : {df.shape[0]} lignes, {df.shape[1]} colonnes")

    return df



# ==========================
# 🔹 NETTOYAGE AÉROPORTS (BASIQUE)
# ==========================

def clean_airports(country_filter: str | None = None) -> pd.DataFrame:
    """
    Nettoie le dataset des aéroports et le sauvegarde dans data/processed/.

    Étapes :
    - garde uniquement les colonnes utiles
    - normalise les noms de colonnes
    - supprime les lignes sans code IATA valide
    - option : filtre sur un pays (ex: 'FR' ou 'France')
    - supprime les lignes avec au moins une valeur manquante
    - sauvegarde dans airports_clean.csv
    """

    print("[INFO] Nettoyage du dataset aéroports...")

    # Charger le CSV brut
    df = load_airports()

    # Normaliser les noms de colonnes
    df.columns = [c.strip().lower() for c in df.columns]

    # Colonnes utiles uniquement
    cols_keep = [
        "iata_code",      # identifiant aéroport (clé principale)
        "name",           # nom complet
        "municipality",   # ville
        "iso_country",    # pays
        "latitude_deg",   # localisation
        "longitude_deg",  # localisation
        "elevation_ft"    # altitude
    ]

    cols_final = [c for c in cols_keep if c in df.columns]
    df = df[cols_final]

    print(f"[INFO] Colonnes conservées : {cols_final}")

    # Supprimer lignes sans code IATA ou code invalide
    before = df.shape[0]
    df = df[df["iata_code"].notna()]
    df = df[df["iata_code"].str.strip().str.len() == 3]
    df["iata_code"] = df["iata_code"].str.upper().str.strip()
    print(f"[INFO] Aéroports sans code IATA supprimés : {before - df.shape[0]}")

    # Option : filtrer par pays
    if country_filter and "iso_country" in df.columns:
        before = df.shape[0]

        # si tu passes "France", on prend les 2 premières lettres → "FR"
        iso_target = country_filter.upper()
        if len(iso_target) > 2:
            iso_target = iso_target[:2]

        df = df[df["iso_country"].str.upper() == iso_target]
        print(f"[INFO] Filtre pays '{country_filter}' (→ {iso_target}) → retirés : {before - df.shape[0]} lignes")

    # Supprimer toutes les lignes où il manque au moins une valeur
    before = df.shape[0]
    df = df.dropna(how="any")
    print(f"[INFO] Lignes avec valeurs manquantes supprimées : {before - df.shape[0]}")

    # Reset index
    df = df.reset_index(drop=True)

    # S'assurer que le dossier processed existe
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

    # Sauvegarde
    df.to_csv(AIRPORTS_CLEAN_PATH, index=False)
    print(f"[INFO] Aéroports nettoyés sauvegardés dans : {AIRPORTS_CLEAN_PATH}")

    print(f"[INFO] Shape finale : {df.shape[0]} lignes, {df.shape[1]} colonnes")

    return df



# ==========================
# 🔹 MAIN (si tu veux lancer direct)
# ==========================

if __name__ == "__main__":
    _ensure_processed_dir()
    clean_airports("FR")
    clean_weather()
    clean_flights()
