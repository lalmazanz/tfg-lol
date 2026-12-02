import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATASET = Path("data/processed/dataset_16_20.csv")
SPLITS = Path("data/processed/match_splits.csv")

RESULTS_DIR = Path("results")
MODELS_DIR = Path("models")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


BASIC_FEATURES = [
    "minute",
    "gold_diff",
    "gold_diff_pct",
    "xp_diff",
    "cs_diff",
    "kill_diff",
    "tower_diff",
    "dragon_diff",
]

EXTENDED_FEATURES = BASIC_FEATURES + [
    "herald_diff",
    "baron_diff",
    "horde_diff",
    "inhibitor_diff",
]


def match_weights(df):
    counts = df.groupby("match_id")["match_id"].transform("size")
    weights = 1.0 / counts.to_numpy(dtype=float)

    return weights / weights.mean()


def evaluate(y, probabilities, weights=None):

    predicted = (probabilities >= 0.5).astype(int)

    return {
        "accuracy": accuracy_score(
            y,
            predicted,
            sample_weight=weights,
        ),
        "roc_auc": roc_auc_score(
            y,
            probabilities,
            sample_weight=weights,
        ),
        "brier": brier_score_loss(
            y,
            probabilities,
            sample_weight=weights,
        ),
        "log_loss": log_loss(
            y,
            probabilities,
            sample_weight=weights,
            labels=[0, 1],
        ),
    }


def main():

    df = pd.read_csv(DATASET)
    splits = pd.read_csv(SPLITS)

    # Nueva característica: interacción entre oro y tiempo.
    df["gold_time_interaction"] = (
        df["gold_diff"] * df["minute"]
    )

    # Validación de las particiones.
    if splits["match_id"].duplicated().any():
        raise ValueError("Partidas duplicadas en los splits")

    if set(df["match_id"]) != set(splits["match_id"]):
        raise ValueError("Los splits no coinciden con el dataset")

    df = df.merge(
        splits[["match_id", "split"]],
        on="match_id",
        validate="many_to_one",
    )

    # El conjunto de prueba permanece reservado.
    train = df[df["split"] == "train"].copy()

    validation = df[
        df["split"] == "validation"
    ].copy()

    if train.empty or validation.empty:
        raise ValueError(
            "Faltan datos de entrenamiento o validación"
        )

    if train["blue_win"].nunique() != 2:
        raise ValueError(
            "Entrenamiento necesita ambas clases"
        )

    if validation["blue_win"].nunique() != 2:
        raise ValueError(
            "Validación necesita ambas clases"
        )

    train_weights = match_weights(train)
    validation_weights = match_weights(validation)

    print("=== REGRESIÓN LOGÍSTICA ===")

    print(
        "Partidas entrenamiento:",
        train["match_id"].nunique(),
    )

    print(
        "Partidas validación:",
        validation["match_id"].nunique(),
    )

    print("Observaciones entrenamiento:", len(train))
    print("Observaciones validación:", len(validation))
    print("Conjunto de prueba: reservado")

    # Configuraciones para el estudio de características.
    configurations = {

        "gold_only": [
            "gold_diff",
        ],

        "gold_relative": [
            "gold_diff_pct",
        ],

        "gold_time": [
            "gold_diff",
            "minute",
        ],

        "gold_combined": [
            "gold_diff",
            "gold_diff_pct",
            "minute",
        ],

        "gold_interaction": [
            "gold_diff",
            "minute",
            "gold_time_interaction",
        ],

        "without_gold": [
            feature
            for feature in BASIC_FEATURES
            if feature not in [
                "gold_diff",
                "gold_diff_pct",
            ]
        ],

        "basic": BASIC_FEATURES,

        "extended": EXTENDED_FEATURES,
    }

    results = []

    predictions = validation[
        ["match_id", "minute", "blue_win"]
    ].copy()

    # Entrenamiento y evaluación de cada configuración.
    for name, features in configurations.items():

        print(f"\n=== MODELO {name.upper()} ===")
        print("Características:", features)

        X_train = train[features]
        X_val = validation[features]

        if not np.isfinite(
            X_train.to_numpy(dtype=float)
        ).all():
            raise ValueError(
                f"Valores inválidos en train: {name}"
            )

        if not np.isfinite(
            X_val.to_numpy(dtype=float)
        ).all():
            raise ValueError(
                f"Valores inválidos en validation: {name}"
            )

        # Estandarización y regresión logística.
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                solver="liblinear",
                C=1.0,
                max_iter=2000,
                random_state=42,
            )),
        ])

        # Control de avisos durante el entrenamiento.
        with warnings.catch_warnings():

            warnings.simplefilter(
                "error",
                RuntimeWarning,
            )

            warnings.simplefilter(
                "error",
                ConvergenceWarning,
            )

            pipeline.fit(
                X_train,
                train["blue_win"],
                model__sample_weight=train_weights,
            )

        # Predicción sobre el conjunto de validación.
        probabilities = pipeline.predict_proba(X_val)[:, 1]

        if not np.isfinite(probabilities).all():
            raise ValueError(
                f"Probabilidades inválidas: {name}"
            )

        predictions[f"prob_{name}"] = probabilities

        # Evaluación con y sin ponderación por partida.
        for evaluation, weights in [
            ("per_observation", None),
            ("equal_match_weight", validation_weights),
        ]:

            metrics = evaluate(
                validation["blue_win"],
                probabilities,
                weights,
            )

            results.append({
                "model": name,
                "evaluation": evaluation,
                "n_features": len(features),
                **metrics,
            })

            print(f"\n{evaluation}")

            for metric, value in metrics.items():
                print(f"{metric}: {value:.4f}")

        # Almacenamiento del modelo.
        model_path = (
            MODELS_DIR / f"logistic_{name}.joblib"
        )

        joblib.dump(pipeline, model_path)

        print("Modelo guardado:", model_path)

    # Almacenamiento de métricas y predicciones.
    metrics_path = (
        RESULTS_DIR / "logistic_validation_metrics.csv"
    )

    predictions_path = (
        RESULTS_DIR / "logistic_validation_predictions.csv"
    )

    pd.DataFrame(results).to_csv(
        metrics_path,
        index=False,
    )

    predictions.to_csv(
        predictions_path,
        index=False,
    )

    print("\n=== ARCHIVOS GENERADOS ===")
    print(metrics_path)
    print(predictions_path)


if __name__ == "__main__":
    main()