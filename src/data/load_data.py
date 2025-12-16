import os
import pandas as pd

from src.utils.config import (
    FLIGHTS_RAW_PATH,
    WEATHER_RAW_PATH,
    AIRPORTS_RAW_PATH,
)


DATASET_PATHS = {
    "flights": FLIGHTS_RAW_PATH,
    "weather": WEATHER_RAW_PATH,
    "airports": AIRPORTS_RAW_PATH,
}


def _read_csv_smart(path: str) -> pd.DataFrame:
    """
    Lecture "intelligente" d'un CSV :
    - essaie encodage utf-8 puis latin-1
    - essaie séparateur ',' puis ';'
    - lève une erreur claire si tout échoue
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"[ERROR] Fichier introuvable : {path}")

    encodings_to_try = ["utf-8", "latin-1"]
    seps_to_try = [",", ";"]

    last_error = None

    for enc in encodings_to_try:
        for sep in seps_to_try:
            try:
                df = pd.read_csv(path, encoding=enc, sep=sep)
                if df.shape[1] == 1:
                    continue
                return df
            except Exception as e:
                last_error = e
                continue

    raise ValueError(
        f"[ERROR] Impossible de lire le fichier {path} avec les encodages {encodings_to_try} "
        f"et les séparateurs {seps_to_try}. Dernière erreur : {last_error}"
    )


def load_data(dataset: str) -> pd.DataFrame:
    """
    Charge un des datasets bruts du projet.

    Parameters
    ----------
    dataset : str
        Nom du dataset parmi : "flights", "weather", "airports"

    Returns
    -------
    pd.DataFrame
        Le DataFrame chargé.
    """
    dataset = dataset.lower()

    if dataset not in DATASET_PATHS:
        raise ValueError(
            f"[ERROR] Dataset inconnu : {dataset}. "
            f"Attendu parmi : {list(DATASET_PATHS.keys())}"
        )

    path = DATASET_PATHS[dataset]

    print(f"[INFO] Chargement du dataset '{dataset}' depuis : {path}")
    df = _read_csv_smart(path)
    print(f"[INFO] Dataset '{dataset}' chargé : {df.shape[0]} lignes, {df.shape[1]} colonnes")

    return df


# Petites fonctions pratiques si tu veux les garder
def load_flights() -> pd.DataFrame:
    return load_data("flights")


def load_weather() -> pd.DataFrame:
    return load_data("weather")


def load_airports() -> pd.DataFrame:
    return load_data("airports")

print(list(load_airports().columns),
list(load_flights().columns),
list(load_weather().columns))

# ['iata_code', 'name', 'municipality', 'iso_country',
#  'latitude_deg', 'longitude_deg', 'elevation_ft']

#['FL_DATE', 'AIRLINE', 'FL_NUMBER', 'ORIGIN', 'DEST',
# 'CRS_DEP_TIME', 'DEP_DELAY', 'ARR_DELAY', 'DISTANCE']

#['Date', 'Time', 'Departure_Airport',
# 'Temperature_Celsius', 'Wind_Speed_knots', 'Visibility_km']

