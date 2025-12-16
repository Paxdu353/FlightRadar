import os
import pandas as pd

from src.utils.config import (
    FLIGHTS_CLEAN_PATH,
    WEATHER_CLEAN_PATH,
    FLIGHTS_WEATHER_MERGED_PATH,
    PROCESSED_DATA_DIR,
)


def merge_flights_weather() -> pd.DataFrame:
    """
    Fusionne les vols nettoyés avec la météo nettoyée.

    ⚠ Les années ne coïncidant pas entre flights et weather,
      on merge sur (origin, mois-jour) au lieu de (date exacte).

    - flights_clean.csv doit contenir :
      ['fl_date', 'airline', 'fl_number', 'origin', 'dest',
       'crs_dep_time', 'dep_delay', 'arr_delay', 'distance']

    - weather_clean.csv doit contenir :
      ['date', 'time', 'departure_airport', 'temperature_celsius',
       'wind_speed_knots', 'visibility_km', 'turbulence_level',
       'origin', 'time_str', 'datetime']
    """

    print("[INFO] Fusion vols + météo (par origin + mois-jour)...")

    # Charger les datasets
    flights = pd.read_csv(FLIGHTS_CLEAN_PATH, parse_dates=["fl_date"])
    weather = pd.read_csv(WEATHER_CLEAN_PATH, parse_dates=["date"])

    # Créer mois-jour (format 'MM-DD') pour les deux
    flights["month_day"] = flights["fl_date"].dt.strftime("%m-%d")
    weather["month_day"] = weather["date"].dt.strftime("%m-%d")

    # On ne garde que les colonnes météo utiles
    weather_cols = [
        "origin",
        "month_day",
        "temperature_celsius",
        "wind_speed_knots",
        "visibility_km",
        "turbulence_level",
    ]
    weather = weather[weather_cols]

    print(f"[INFO] Shape flights_clean : {flights.shape}")
    print(f"[INFO] Shape weather_clean : {weather.shape}")

    # Merge sur origin + mois-jour
    merged = pd.merge(
        flights,
        weather,
        on=["origin", "month_day"],
        how="left",
        suffixes=("", "_weather"),
    )

    print(f"[INFO] Shape après merge vols+météo : {merged.shape}")

    # Sauvegarde
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    merged.to_csv(FLIGHTS_WEATHER_MERGED_PATH, index=False)
    print(f"[INFO] Dataset fusionné sauvegardé dans : {FLIGHTS_WEATHER_MERGED_PATH}")

    return merged

def clean_merged_weather(df: pd.DataFrame) -> pd.DataFrame:
    """
    Nettoie le dataset fusionné vols + météo :
    - supprime les lignes où la météo n'a pas été trouvée
    - réinitialise l'index
    - sauvegarde le fichier nettoyé
    """

    print("[INFO] Nettoyage du merge vols + météo...")

    before = df.shape[0]

    # Colonnes météo obligatoires
    weather_columns = [
        "temperature_celsius",
        "wind_speed_knots",
        "visibility_km",
        "turbulence_level"
    ]

    # Supprimer toutes les lignes avec NaN dans ces colonnes
    df = df.dropna(subset=weather_columns)

    removed = before - df.shape[0]
    print(f"[INFO] Lignes supprimées (météo manquante) : {removed}")

    df = df.reset_index(drop=True)

    # Sauvegarde
    df.to_csv(FLIGHTS_WEATHER_MERGED_PATH, index=False)
    print(f"[INFO] Dataset fusionné nettoyé sauvegardé dans : {FLIGHTS_WEATHER_MERGED_PATH}")

    return df


def merge_f_w():
    df = merge_flights_weather()
    df = clean_merged_weather(df)

    return df

if __name__ == "__main__":
    merge_f_w()
