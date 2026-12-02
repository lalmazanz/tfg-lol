
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATASET_PATH = Path("data/processed/dataset_16_20.csv")
SPLITS_PATH = Path("data/processed/match_splits.csv")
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
    "dragon_diff"
]

EXTENDED_FEATURES = BASIC_FEATURES + [
    "herald_diff",
    "baron_diff",
    "horde_diff",
    "inhibitor_diff"
]


def match_weights(df):
    counts = df.groupby("match_id")["match_id"].transform("size")
    weights = (1.0 / counts).to_numpy(dtype=float)
    return weights * (len(weights) / weights.sum())


def evaluate(y, probabilities, weights=None):
    return {
        "roc_auc": roc_auc_score(
            y,
            probabilities,
            sample_weight=weights
        ),
        "brier": brier_score_loss(
            y,
            probabilities,
            sample_weight=weights
        ),
        "log_loss": log_loss(
            y,
            probabilities,
            sample_weight=weights,
            labels=[0, 1]
        )
    }


def report_metrics(name, metrics):
    print(f"\n{name}")
    print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
    print(f"Brier Score: {metrics['brier']:.4f}")
    print(f"Log-Loss: {metrics['log_loss']:.4f}")


def validate_features(df, features, name):
    values = df[features].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            f"Hay características no finitas en {name}"
        )


def main():
    df = pd.read_csv(DATASET_PATH)
    splits = pd.read_csv(SPLITS_PATH)

    if splits["match_id"].duplicated().any():
        raise ValueError(
            "Hay partidas duplicadas en los splits"
        )

    if set(df["match_id"]) != set(splits["match_id"]):
        raise ValueError(
            "Los splits no coinciden con el dataset"
        )

    if not splits["split"].isin(
        ["train", "validation", "test"]
    ).all():
        raise ValueError("Hay particiones desconocidas")

    df = df.merge(
        splits[["match_id", "split"]],
        on="match_id",
        how="left",
        validate="many_to_one"
    )

    if df["split"].isna().any():
        raise ValueError(
            "Hay observaciones sin conjunto asignado"
        )

    train = df[df["split"] == "train"].copy()
    validation = df[df["split"] == "validation"].copy()

    if train.empty or validation.empty:
        raise ValueError(
            "Faltan datos de entrenamiento o validación"
        )

    if train["blue_win"].nunique() != 2:
        raise ValueError(
            "Entrenamiento necesita las dos clases"
        )

    if validation["blue_win"].nunique() != 2:
        raise ValueError(
            "Validación necesita las dos clases"
        )

    train_weights = match_weights(train)
    validation_weights = match_weights(validation)

    print("=== REGRESIÓN LOGÍSTICA ===")
    print(
        "Partidas entrenamiento:",
        train["match_id"].nunique()
    )
    print(
        "Partidas validación:",
        validation["match_id"].nunique()
    )
    print("Observaciones entrenamiento:", len(train))
    print("Observaciones validación:", len(validation))
    print("Prueba reservada: no se utiliza")

    print("\n=== PESOS DE ENTRENAMIENTO ===")
    print("Peso mínimo:", round(train_weights.min(), 6))
    print("Peso máximo:", round(train_weights.max(), 6))
    print("Peso medio:", round(train_weights.mean(), 6))

    results = []

    predictions = validation[
        ["match_id", "minute", "blue_win"]
    ].copy()

    configurations = {
        "basic": BASIC_FEATURES,
        "extended": EXTENDED_FEATURES
    }

    for name, features in configurations.items():
        print(f"\n=== MODELO {name.upper()} ===")
        print("Características:", len(features))

        validate_features(train, features, "entrenamiento")
        validate_features(validation, features, "validación")

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    solver="liblinear",
                    C=1.0,
                    max_iter=2000,
                    random_state=42
                )
            )
        ])

        with warnings.catch_warnings():
            warnings.simplefilter(
                "error",
                RuntimeWarning
            )
            warnings.simplefilter(
                "error",
                ConvergenceWarning
            )

            pipeline.fit(
                train[features],
                train["blue_win"],
                model__sample_weight=train_weights
            )

        model = pipeline.named_steps["model"]

        if not np.isfinite(model.coef_).all():
            raise ValueError(
                f"Coeficientes no finitos: {name}"
            )

        if not np.isfinite(model.intercept_).all():
            raise ValueError(
                f"Intercepto no finito: {name}"
            )

        print(
            "Iteraciones del optimizador:",
            model.n_iter_
        )

        probabilities = pipeline.predict_proba(
            validation[features]
        )[:, 1]

        if not np.isfinite(probabilities).all():
            raise ValueError(
                f"Probabilidades no finitas: {name}"
            )

        if not (
            (probabilities >= 0)
            & (probabilities <= 1)
        ).all():
            raise ValueError(
                f"Probabilidades fuera de rango: {name}"
            )

        predictions[f"prob_{name}"] = probabilities

        metrics_rows = evaluate(
            validation["blue_win"],
            probabilities
        )

        metrics_matches = evaluate(
            validation["blue_win"],
            probabilities,
            validation_weights
        )

        report_metrics(
            "Validación por observación",
            metrics_rows
        )

        report_metrics(
            "Validación con igual peso por partida",
            metrics_matches
        )

        for evaluation_type, metrics in [
            ("per_observation", metrics_rows),
            ("equal_match_weight", metrics_matches)
        ]:
            results.append({
                "model": name,
                "evaluation": evaluation_type,
                "n_features": len(features),
                **metrics
            })

        joblib.dump(
            pipeline,
            MODELS_DIR / f"logistic_{name}.joblib"
        )

    baseline_probability = float(
        np.average(
            train["blue_win"],
            weights=train_weights
        )
    )

    baseline_predictions = np.full(
        len(validation),
        baseline_probability
    )

    print("\n=== MODELO CONSTANTE ===")
    print(
        "Probabilidad estimada de victoria azul:",
        round(baseline_probability, 6)
    )

    for evaluation_type, weights in [
        ("per_observation", None),
        ("equal_match_weight", validation_weights)
    ]:
        metrics = evaluate(
            validation["blue_win"],
            baseline_predictions,
            weights
        )

        results.append({
            "model": "constant",
            "evaluation": evaluation_type,
            "n_features": 0,
            **metrics
        })

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        RESULTS_DIR / "logistic_validation_metrics.csv",
        index=False
    )

    predictions.to_csv(
        RESULTS_DIR / "logistic_validation_predictions.csv",
        index=False
    )

    print("\n=== COMPARACIÓN FINAL EN VALIDACIÓN ===")
    print(
        results_df.round(4).to_string(index=False)
    )

    print("\n=== ARCHIVOS GENERADOS ===")
    print(
        MODELS_DIR / "logistic_basic.joblib"
    )
    print(
        MODELS_DIR / "logistic_extended.joblib"
    )
    print(
        RESULTS_DIR / "logistic_validation_metrics.csv"
    )
    print(
        RESULTS_DIR / "logistic_validation_predictions.csv"
    )


if __name__ == "__main__":
    main()
