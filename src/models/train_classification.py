# src/models/train_classification.py

import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.ensemble import HistGradientBoostingClassifier

from src.utils.config import (
    FEATURES_FINAL_PATH,
    CLASSIFICATION_MODEL_PATH,
    ENCODER_SCALER_PATH,
    TEST_SIZE,
    SEED,
)

BEST_PARAMS = {
    "learning_rate": 0.2,
    "max_bins": 128,
    "max_depth": None,
    "max_leaf_nodes": 255,
    "min_samples_leaf": 50,
    "l2_regularization": 5.0,
}


def load_features() -> pd.DataFrame:
    if not os.path.exists(FEATURES_FINAL_PATH):
        raise FileNotFoundError(
            f"[ERREUR] Fichier features_final.csv introuvable : {FEATURES_FINAL_PATH}\n"
            f"Assure-toi d'avoir lancé src/features/build_features.py avant."
        )
    print(f"[INFO] Chargement des features depuis : {FEATURES_FINAL_PATH}")
    df = pd.read_csv(FEATURES_FINAL_PATH)
    print(f"[INFO] Shape features_final : {df.shape}")
    return df


def train_classification_model() -> Pipeline:
    # 1) Chargement
    df = load_features()
    if "is_late" not in df.columns:
        raise ValueError("[ERREUR] La colonne 'is_late' est absente.")

    y = df["is_late"].astype(int)
    X = df[
        [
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
    ].copy()

    # 2) Nettoyage NaN
    mask_notna = X.notna().all(axis=1) & y.notna()
    X, y = X[mask_notna], y[mask_notna]

    # 3) Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=y,
    )
    print(f"\n[INFO] Train size : {X_train.shape[0]}, Test size : {X_test.shape[0]}")

    # 4) Preprocess
    categorical = ["airline", "origin", "dest", "turbulence_level"]
    numerical = [
        "dep_hour",
        "day_of_week",
        "month",
        "distance",
        "temperature_celsius",
        "wind_speed_knots",
        "visibility_km",
    ]

    preprocessor = ColumnTransformer(
        [
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                categorical,
            ),
            ("num", "passthrough", numerical),
        ],
        remainder="drop",
    )

    # 5) Modèle avec les BEST PARAMS
    clf = HistGradientBoostingClassifier(
        random_state=SEED,
        class_weight="balanced",
        **BEST_PARAMS,
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", clf),
        ]
    )

    # 6) Entraînement
    print("\n[INFO] Entraînement du modèle (best params)…")
    model.fit(X_train, y_train)

    # 7) Évaluation
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)

    print("\n========== 📊 PERFORMANCE (TEST) ==========")
    print(f"Accuracy : {accuracy_score(y_test, y_pred):.3f}")
    print(f"AUC      : {auc:.3f}\n")

    print("----- Rapport (test) -----")
    print(classification_report(y_test, y_pred))

    print("----- Matrice de confusion -----")
    print(confusion_matrix(y_test, y_pred))

    # 8) Sauvegarde
    os.makedirs(os.path.dirname(CLASSIFICATION_MODEL_PATH), exist_ok=True)
    joblib.dump(model, CLASSIFICATION_MODEL_PATH)
    print(f"[INFO] Modèle sauvegardé : {CLASSIFICATION_MODEL_PATH}")

    joblib.dump(model.named_steps["preprocessor"], ENCODER_SCALER_PATH)
    print(f"[INFO] Préprocesseur sauvegardé : {ENCODER_SCALER_PATH}")

    return model


if __name__ == "__main__":
    train_classification_model()
