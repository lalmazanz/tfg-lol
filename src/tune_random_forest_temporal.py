import json

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    ParameterSampler,
    StratifiedGroupKFold,
)
from sklearn.metrics import log_loss

from train_logistic import (
    SPLITS,
    RESULTS_DIR,
    MODELS_DIR,
    match_weights,
    evaluate,
)

from train_temporal_models import (
    DATASET,
    CONFIGURATIONS,
)


RANDOM_STATE = 42
N_SPLITS = 3
N_ITER = 20

MODEL_NAME = "random_forest_extended_temporal_tuned"

FEATURES = CONFIGURATIONS["extended_temporal"]


# Configuración utilizada anteriormente.
REFERENCE_PARAMETERS = {
    "n_estimators": 150,
    "max_depth": 8,
    "min_samples_leaf": 100,
    "max_features": "sqrt",
    "min_samples_split": 2,
    "max_samples": None,
}


PARAMETER_SPACE = {
    "n_estimators": [150, 300, 500],

    "max_depth": [4, 6, 8, 10, 12, None],

    "min_samples_leaf": [20, 50, 100, 150, 200],

    "max_features": ["sqrt", 0.3, 0.5, 0.75, 1.0],

    "min_samples_split": [2, 20, 50, 100],

    "max_samples": [0.7, 0.85, 1.0, None],
}


def create_model(parameters):

    return RandomForestClassifier(
        **parameters,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        bootstrap=True,
    )


def main():

    df = pd.read_csv(DATASET)
    splits = pd.read_csv(SPLITS)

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

    train = df[
        df["split"] == "train"
    ].reset_index(drop=True)

    validation = df[
        df["split"] == "validation"
    ].reset_index(drop=True)

    if train.empty or validation.empty:
        raise ValueError("Particiones vacías")

    for subset in [train, validation]:

        if not np.isfinite(
            subset[FEATURES].to_numpy(dtype=float)
        ).all():
            raise ValueError("Características no finitas")

    train_weights = match_weights(train)

    validation_weights = match_weights(validation)

    print("=== OPTIMIZACIÓN RANDOM FOREST TEMPORAL ===")

    print("Características:", len(FEATURES))
    print("Partidas entrenamiento:", train["match_id"].nunique())
    print("Partidas validación:", validation["match_id"].nunique())
    print("Observaciones entrenamiento:", len(train))
    print("Observaciones validación:", len(validation))
    print("Conjunto de prueba: reservado")

    # Validación cruzada agrupada por partida.
    cv = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    folds = list(
        cv.split(
            train[FEATURES],
            train["blue_win"],
            groups=train["match_id"],
        )
    )

    prepared_folds = []

    for fold_number, (train_idx, val_idx) in enumerate(
        folds, start=1
    ):

        fold_train = train.iloc[train_idx]
        fold_val = train.iloc[val_idx]

        train_matches = set(fold_train["match_id"])
        val_matches = set(fold_val["match_id"])

        if train_matches & val_matches:
            raise ValueError("Fuga de información entre folds")

        if fold_train["blue_win"].nunique() != 2:
            raise ValueError("Fold train sin ambas clases")

        if fold_val["blue_win"].nunique() != 2:
            raise ValueError("Fold validation sin ambas clases")

        prepared_folds.append({
            "X_train": fold_train[FEATURES],
            "y_train": fold_train["blue_win"],
            "w_train": match_weights(fold_train),

            "X_val": fold_val[FEATURES],
            "y_val": fold_val["blue_win"],
            "w_val": match_weights(fold_val),

            "n_matches": len(val_matches),
        })

        print(
            f"Fold {fold_number}: "
            f"{len(train_matches)} partidas train, "
            f"{len(val_matches)} partidas validation"
        )

    # La configuración anterior también participa
    # en la búsqueda de hiperparámetros.
    candidates = [REFERENCE_PARAMETERS.copy()]

    sampled = list(
        ParameterSampler(
            PARAMETER_SPACE,
            n_iter=N_ITER,
            random_state=RANDOM_STATE,
        )
    )

    for parameters in sampled:

        if parameters not in candidates:
            candidates.append(parameters)

        if len(candidates) == N_ITER:
            break

    results = []

    best_loss = np.inf
    best_parameters = None

    for iteration, parameters in enumerate(
        candidates, start=1
    ):

        fold_losses = []
        fold_match_counts = []

        print(
            f"\n=== COMBINACIÓN {iteration}/{len(candidates)} ===",
            flush=True,
        )

        print(parameters, flush=True)

        for fold_number, fold in enumerate(
            prepared_folds, start=1
        ):

            model = create_model(parameters)

            model.fit(
                fold["X_train"],
                fold["y_train"],
                sample_weight=fold["w_train"],
            )

            probabilities = model.predict_proba(
                fold["X_val"]
            )[:, 1]

            if not np.isfinite(probabilities).all():
                raise ValueError("Probabilidades no finitas")

            loss = log_loss(
                fold["y_val"],
                probabilities,
                sample_weight=fold["w_val"],
                labels=[0, 1],
            )

            fold_losses.append(loss)

            fold_match_counts.append(
                fold["n_matches"]
            )

            print(
                f"Fold {fold_number}: "
                f"Log-Loss = {loss:.6f}",
                flush=True,
            )

        mean_loss = np.average(
            fold_losses,
            weights=fold_match_counts,
        )

        std_loss = np.std(fold_losses)

        results.append({
            "iteration": iteration,
            "reference_configuration": iteration == 1,
            "cv_log_loss": mean_loss,
            "cv_std": std_loss,
            "fold_1_log_loss": fold_losses[0],
            "fold_2_log_loss": fold_losses[1],
            "fold_3_log_loss": fold_losses[2],
            **parameters,
        })

        print(
            f"CV Log-Loss: {mean_loss:.6f}",
            flush=True,
        )

        if mean_loss < best_loss:

            best_loss = mean_loss
            best_parameters = parameters.copy()

            print("Nueva mejor configuración")

        # Guardado progresivo.
        pd.DataFrame(results).to_csv(
            RESULTS_DIR / "rf_temporal_cv_results.csv",
            index=False,
        )

    print("\n=== MEJORES HIPERPARÁMETROS ===")

    print(best_parameters)

    print(f"CV Log-Loss: {best_loss:.6f}")

    # Reentrenamiento con todo el conjunto train.
    best_model = create_model(best_parameters)

    best_model.fit(
        train[FEATURES],
        train["blue_win"],
        sample_weight=train_weights,
    )

    probabilities = best_model.predict_proba(
        validation[FEATURES]
    )[:, 1]

    if not np.isfinite(probabilities).all():
        raise ValueError("Probabilidades no finitas")

    if not (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all():
        raise ValueError("Probabilidades inválidas")

    validation_results = []

    print("\n=== RESULTADOS SOBRE VALIDACIÓN ===")

    for evaluation, weights in [
        ("per_observation", None),
        ("equal_match_weight", validation_weights),
    ]:

        metrics = evaluate(
            validation["blue_win"],
            probabilities,
            weights,
        )

        validation_results.append({
            "model": MODEL_NAME,
            "evaluation": evaluation,
            "n_features": len(FEATURES),
            "cv_log_loss": best_loss,
            **metrics,
        })

        print(f"\n{evaluation}")

        for metric, value in metrics.items():

            print(f"{metric}: {value:.6f}")

    # Guardado del modelo.
    model_path = MODELS_DIR / f"{MODEL_NAME}.joblib"

    joblib.dump(best_model, model_path)

    # Guardado de predicciones.
    predictions = validation[
        ["match_id", "minute", "blue_win"]
    ].copy()

    predictions[f"prob_{MODEL_NAME}"] = probabilities

    predictions.to_csv(
        RESULTS_DIR / "rf_temporal_tuned_predictions.csv",
        index=False,
    )

    # Guardado de métricas.
    pd.DataFrame(validation_results).to_csv(
        RESULTS_DIR / "rf_temporal_tuned_metrics.csv",
        index=False,
    )

    # Guardado de metadatos.
    metadata = {
        "model": MODEL_NAME,
        "algorithm": "random_forest",
        "features": FEATURES,
        "parameters": {
            **best_parameters,
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
            "bootstrap": True,
        },
        "cv_log_loss": float(best_loss),
        "n_splits": N_SPLITS,
        "n_candidates": len(candidates),
    }

    with open(
        RESULTS_DIR / "rf_temporal_best_parameters.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n=== MEJORES COMBINACIONES ===")

    print(
        pd.DataFrame(results)
        .sort_values("cv_log_loss")
        .head(5)
        .to_string(index=False)
    )

    print("\n=== OPTIMIZACIÓN FINALIZADA ===")

    print("Modelo guardado:", model_path)

    print("Conjunto de prueba: reservado")


if __name__ == "__main__":
    main()