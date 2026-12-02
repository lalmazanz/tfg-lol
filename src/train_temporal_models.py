from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from train_logistic import (
    SPLITS,
    RESULTS_DIR,
    MODELS_DIR,
    BASIC_FEATURES,
    EXTENDED_FEATURES,
    match_weights,
    evaluate,
)

from build_temporal_features import TEMPORAL_FEATURES


DATASET = Path(
    "data/processed/dataset_16_20_temporal.csv"
)

RANDOM_STATE = 42

GOLD_TEMPORAL_FEATURES = [
    "gold_diff",
    "minute",
    "gold_time_interaction",
    "gold_diff_change_3m",
    "gold_diff_change_5m",
    "gold_diff_max_so_far",
    "gold_diff_min_so_far",
    "gold_diff_from_peak",
]

CONFIGURATIONS = {
    "gold_temporal": GOLD_TEMPORAL_FEATURES,

    "basic_temporal": (
        BASIC_FEATURES + TEMPORAL_FEATURES
    ),

    "extended_temporal": (
        EXTENDED_FEATURES + TEMPORAL_FEATURES
    ),
}

REFERENCE_CONFIGURATIONS = {
    "gold_temporal": "gold_interaction",
    "basic_temporal": "basic",
    "extended_temporal": "extended",
}

MODEL_CLASSES = {
    "random_forest": RandomForestClassifier,
    "xgboost": XGBClassifier,
    "lightgbm": LGBMClassifier,
}

FIXED_PARAMETERS = {
    "random_forest": {
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    },

    "xgboost": {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    },

    "lightgbm": {
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "verbosity": -1,
        "subsample_freq": 1,
    },
}

INTEGER_PARAMETERS = {
    "n_estimators",
    "max_depth",
    "min_samples_leaf",
    "num_leaves",
    "min_child_samples",
}


def load_best_parameters():

    path = RESULTS_DIR / "tuning_best_parameters.csv"

    return pd.read_csv(path)


def get_parameters(algorithm, configuration, tuning):

    reference = REFERENCE_CONFIGURATIONS[configuration]

    reference_name = f"{algorithm}_{reference}_tuned"

    row = tuning[
        tuning["model"] == reference_name
    ]

    if len(row) != 1:
        raise ValueError(
            f"No se encuentran hiperparámetros: "
            f"{reference_name}"
        )

    parameters = row.iloc[0].dropna().to_dict()

    parameters.pop("model", None)
    parameters.pop("cv_log_loss", None)

    for name, value in parameters.items():

        if name in INTEGER_PARAMETERS:
            parameters[name] = int(value)

        elif name == "max_features":

            if value != "sqrt":
                parameters[name] = float(value)

        elif isinstance(value, np.generic):
            parameters[name] = value.item()

    return parameters


def create_model(algorithm, configuration, tuning):

    if algorithm == "logistic":

        parameters = {
            "solver": "liblinear",
            "C": 1.0,
            "max_iter": 2000,
            "random_state": RANDOM_STATE,
        }

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(**parameters)),
        ])

        return model, parameters

    parameters = get_parameters(
        algorithm,
        configuration,
        tuning,
    )

    full_parameters = {
        **FIXED_PARAMETERS[algorithm],
        **parameters,
    }

    model = MODEL_CLASSES[algorithm](
        **full_parameters
    )

    return model, full_parameters


def main():

    df = pd.read_csv(DATASET)
    splits = pd.read_csv(SPLITS)

    tuning = load_best_parameters()

    df["gold_time_interaction"] = (
        df["gold_diff"] * df["minute"]
    )

    if df.duplicated(["match_id", "minute"]).any():
        raise ValueError("Observaciones duplicadas")

    if splits["match_id"].duplicated().any():
        raise ValueError("Partidas duplicadas en splits")

    if set(df["match_id"]) != set(splits["match_id"]):
        raise ValueError("Los splits no coinciden")

    df = df.merge(
        splits[["match_id", "split"]],
        on="match_id",
        validate="many_to_one",
    )

    train = df[df["split"] == "train"].copy()

    validation = df[
        df["split"] == "validation"
    ].copy()

    if train.empty or validation.empty:
        raise ValueError("Particiones vacías")

    if set(train["match_id"]) & set(validation["match_id"]):
        raise ValueError("Fuga de información entre conjuntos")

    train_weights = match_weights(train)

    validation_weights = match_weights(validation)

    print("=== MODELOS CON CARACTERÍSTICAS TEMPORALES ===")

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

    algorithms = [
        "logistic",
        "random_forest",
        "xgboost",
        "lightgbm",
    ]

    results = []
    model_metadata = []

    predictions = validation[
        ["match_id", "minute", "blue_win"]
    ].copy()

    for algorithm in algorithms:

        for configuration, features in CONFIGURATIONS.items():

            name = f"{algorithm}_{configuration}"

            print(f"\n=== MODELO {name.upper()} ===")

            print("Número de características:", len(features))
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

            model, parameters = create_model(
                algorithm,
                configuration,
                tuning,
            )

            print("Hiperparámetros:", parameters)

            if algorithm == "logistic":

                model.fit(
                    X_train,
                    train["blue_win"],
                    model__sample_weight=train_weights,
                )

            else:

                model.fit(
                    X_train,
                    train["blue_win"],
                    sample_weight=train_weights,
                )

            probabilities = model.predict_proba(
                X_val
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
                    f"Probabilidades inválidas: {name}"
                )

            predictions[f"prob_{name}"] = probabilities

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

            model_path = MODELS_DIR / f"{name}.joblib"

            joblib.dump(model, model_path)

            print("Modelo guardado:", model_path)

            model_metadata.append({
                "model": name,
                "algorithm": algorithm,
                "configuration": configuration,
                "features": features,
                "parameters": parameters,
            })

            # Guardado progresivo de resultados.

            pd.DataFrame(results).to_csv(
                RESULTS_DIR / "temporal_validation_metrics.csv",
                index=False,
            )

            predictions.to_csv(
                RESULTS_DIR / "temporal_validation_predictions.csv",
                index=False,
            )

            with open(
                RESULTS_DIR / "temporal_model_metadata.json",
                "w",
                encoding="utf-8",
            ) as file:

                json.dump(
                    model_metadata,
                    file,
                    indent=4,
                    ensure_ascii=False,
                )

    print("\n=== ENTRENAMIENTO FINALIZADO ===")

    summary = pd.DataFrame(results)

    summary = summary[
        summary["evaluation"] == "equal_match_weight"
    ]

    print(
        summary.sort_values("log_loss")[
            [
                "model",
                "n_features",
                "accuracy",
                "roc_auc",
                "brier",
                "log_loss",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()