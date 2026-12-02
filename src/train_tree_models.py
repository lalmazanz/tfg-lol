from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from train_logistic import (
    DATASET,
    SPLITS,
    RESULTS_DIR,
    MODELS_DIR,
    BASIC_FEATURES,
    EXTENDED_FEATURES,
    match_weights,
    evaluate,
)


def main():

    df = pd.read_csv(DATASET)
    splits = pd.read_csv(SPLITS)

    if splits["match_id"].duplicated().any():
        raise ValueError("Partidas duplicadas en los splits")

    if set(df["match_id"]) != set(splits["match_id"]):
        raise ValueError("Los splits no coinciden con el dataset")

    df = df.merge(
        splits[["match_id", "split"]],
        on="match_id",
        validate="many_to_one",
    )

    train = df[df["split"] == "train"].copy()
    validation = df[df["split"] == "validation"].copy()

    train_weights = match_weights(train)
    validation_weights = match_weights(validation)

    print("=== MODELOS BASADOS EN ÁRBOLES ===")
    print("Partidas entrenamiento:", train["match_id"].nunique())
    print("Partidas validación:", validation["match_id"].nunique())
    print("Observaciones entrenamiento:", len(train))
    print("Observaciones validación:", len(validation))
    print("Conjunto de prueba: reservado")

    configurations = {
        "gold_only": ["gold_diff"],
        "basic": BASIC_FEATURES,
        "extended": EXTENDED_FEATURES,
    }

    model_factories = {
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=20,
            random_state=42,
            n_jobs=-1,
        ),

        "xgboost": lambda: XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
        ),

        "lightgbm": lambda: LGBMClassifier(
            n_estimators=300,
            max_depth=6,
            num_leaves=31,
            learning_rate=0.05,
            min_child_samples=30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        ),
    }

    results = []

    predictions = validation[
        ["match_id", "minute", "blue_win"]
    ].copy()

    for algorithm, factory in model_factories.items():

        for configuration, features in configurations.items():

            name = f"{algorithm}_{configuration}"

            print(f"\n=== MODELO {name.upper()} ===")
            print("Características:", features)

            X_train = train[features]
            X_val = validation[features]

            if not np.isfinite(X_train.to_numpy(dtype=float)).all():
                raise ValueError(f"Valores inválidos en train: {name}")

            if not np.isfinite(X_val.to_numpy(dtype=float)).all():
                raise ValueError(f"Valores inválidos en validation: {name}")

            model = factory()

            model.fit(
                X_train,
                train["blue_win"],
                sample_weight=train_weights,
            )

            probabilities = model.predict_proba(X_val)[:, 1]

            if not np.isfinite(probabilities).all():
                raise ValueError(f"Probabilidades inválidas: {name}")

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

    metrics_path = RESULTS_DIR / "tree_validation_metrics.csv"
    predictions_path = RESULTS_DIR / "tree_validation_predictions.csv"

    pd.DataFrame(results).to_csv(metrics_path, index=False)
    predictions.to_csv(predictions_path, index=False)

    print("\n=== ARCHIVOS GENERADOS ===")
    print(metrics_path)
    print(predictions_path)


if __name__ == "__main__":
    main()