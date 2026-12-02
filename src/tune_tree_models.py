import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    ParameterSampler,
    StratifiedGroupKFold,
)
from sklearn.metrics import log_loss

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


RANDOM_STATE = 42
N_ITER = 8
N_SPLITS = 3


CONFIGURATIONS = {
    "basic": BASIC_FEATURES,

    "extended": EXTENDED_FEATURES,

    "gold_interaction": [
        "gold_diff",
        "minute",
        "gold_time_interaction",
    ],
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


PARAMETER_SPACES = {
    "random_forest": {
        "n_estimators": [150, 300],
        "max_depth": [3, 5, 8, 10],
        "min_samples_leaf": [20, 50, 100, 200],
        "max_features": [1.0, "sqrt"],
    },

    "xgboost": {
        "n_estimators": [100, 200, 300],
        "max_depth": [2, 3, 4],
        "learning_rate": [0.01, 0.03, 0.05],
        "min_child_weight": [5, 15, 30],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
        "reg_lambda": [1.0, 5.0, 10.0],
    },

    "lightgbm": {
        "n_estimators": [100, 200, 300],
        "max_depth": [2, 3, 4, 6],
        "num_leaves": [7, 15, 31],
        "learning_rate": [0.01, 0.03, 0.05],
        "min_child_samples": [30, 60, 100, 200],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
        "reg_lambda": [1.0, 5.0, 10.0],
    },
}


def create_model(algorithm, parameters):

    return MODEL_CLASSES[algorithm](
        **FIXED_PARAMETERS[algorithm],
        **parameters,
    )


def main():

    df = pd.read_csv(DATASET)
    splits = pd.read_csv(SPLITS)

    df["gold_time_interaction"] = (
        df["gold_diff"] * df["minute"]
    )

    if splits["match_id"].duplicated().any():
        raise ValueError("Partidas duplicadas en splits")

    if set(df["match_id"]) != set(splits["match_id"]):
        raise ValueError("Los splits no coinciden con el dataset")

    df = df.merge(
        splits[["match_id", "split"]],
        on="match_id",
        validate="many_to_one",
    )

    train = df[df["split"] == "train"].copy()

    validation = df[
        df["split"] == "validation"
    ].copy()

    train = train.reset_index(drop=True)
    validation = validation.reset_index(drop=True)

    print("=== OPTIMIZACIÓN DE HIPERPARÁMETROS ===")
    print("Partidas entrenamiento:", train["match_id"].nunique())
    print("Partidas validación:", validation["match_id"].nunique())
    print("Observaciones entrenamiento:", len(train))
    print("Observaciones validación:", len(validation))
    print("Conjunto de prueba: reservado")

    train_weights = match_weights(train)
    validation_weights = match_weights(validation)

    cv = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    folds = list(cv.split(
        train,
        train["blue_win"],
        groups=train["match_id"],
    ))

    # Comprobar que ninguna partida aparece
    # simultáneamente en ambos conjuntos.

    for fold_number, (train_idx, val_idx) in enumerate(
        folds, start=1
    ):

        fold_train = train.iloc[train_idx]
        fold_val = train.iloc[val_idx]

        train_matches = set(fold_train["match_id"])
        val_matches = set(fold_val["match_id"])

        if train_matches.intersection(val_matches):
            raise ValueError("Fuga de información entre folds")

        if fold_train["blue_win"].nunique() != 2:
            raise ValueError("Fold de entrenamiento sin ambas clases")

        if fold_val["blue_win"].nunique() != 2:
            raise ValueError("Fold de validación sin ambas clases")

        print(
            f"Fold {fold_number}: "
            f"{len(train_matches)} partidas train, "
            f"{len(val_matches)} partidas validation"
        )

    cv_results = []
    validation_results = []
    best_parameters = []

    predictions = validation[
        ["match_id", "minute", "blue_win"]
    ].copy()

    for algorithm, parameter_space in PARAMETER_SPACES.items():

        candidates = list(ParameterSampler(
            parameter_space,
            n_iter=N_ITER,
            random_state=RANDOM_STATE,
        ))

        for configuration, features in CONFIGURATIONS.items():

            name = f"{algorithm}_{configuration}_tuned"

            print(f"\n=== {name.upper()} ===")
            print("Características:", features)

            best_loss = np.inf
            best_params = None

            for iteration, parameters in enumerate(
                candidates, start=1
            ):

                fold_losses = []
                fold_match_counts = []

                for train_idx, val_idx in folds:

                    fold_train = train.iloc[train_idx]
                    fold_val = train.iloc[val_idx]

                    # Recalcular los pesos dentro de cada fold.
                    fold_train_weights = match_weights(fold_train)
                    fold_val_weights = match_weights(fold_val)

                    model = create_model(
                        algorithm,
                        parameters,
                    )

                    model.fit(
                        fold_train[features],
                        fold_train["blue_win"],
                        sample_weight=fold_train_weights,
                    )

                    probabilities = model.predict_proba(
                        fold_val[features]
                    )[:, 1]

                    if not np.isfinite(probabilities).all():
                        raise ValueError(
                            f"Probabilidades inválidas: {name}"
                        )

                    loss = log_loss(
                        fold_val["blue_win"],
                        probabilities,
                        sample_weight=fold_val_weights,
                        labels=[0, 1],
                    )

                    fold_losses.append(loss)

                    fold_match_counts.append(
                        fold_val["match_id"].nunique()
                    )

                mean_loss = np.average(
                    fold_losses,
                    weights=fold_match_counts,
                )

                std_loss = np.std(fold_losses)

                cv_results.append({
                    "model": name,
                    "iteration": iteration,
                    "cv_log_loss": mean_loss,
                    "cv_std": std_loss,
                    "fold_1_log_loss": fold_losses[0],
                    "fold_2_log_loss": fold_losses[1],
                    "fold_3_log_loss": fold_losses[2],
                    **parameters,
                })

                print(
                    f"Combinación {iteration}/{N_ITER} "
                    f"- CV Log-Loss: {mean_loss:.4f}",
                    flush=True,
                )

                if mean_loss < best_loss:

                    best_loss = mean_loss
                    best_params = parameters.copy()

            print("\nMejores hiperparámetros:")
            print(best_params)
            print(f"Mejor CV Log-Loss: {best_loss:.4f}")

            best_parameters.append({
                "model": name,
                "cv_log_loss": best_loss,
                **best_params,
            })

            # Reentrenar utilizando todo el conjunto
            # de entrenamiento original.

            best_model = create_model(
                algorithm,
                best_params,
            )

            best_model.fit(
                train[features],
                train["blue_win"],
                sample_weight=train_weights,
            )

            probabilities = best_model.predict_proba(
                validation[features]
            )[:, 1]

            if not np.isfinite(probabilities).all():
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

                validation_results.append({
                    "model": name,
                    "evaluation": evaluation,
                    "n_features": len(features),
                    "cv_log_loss": best_loss,
                    **metrics,
                })

                print(f"\n{evaluation}")

                for metric, value in metrics.items():
                    print(f"{metric}: {value:.4f}")

            model_path = MODELS_DIR / f"{name}.joblib"

            joblib.dump(best_model, model_path)

            print("Modelo guardado:", model_path)

            # Guardar los resultados progresivamente.

            pd.DataFrame(cv_results).to_csv(
                RESULTS_DIR / "tuning_cv_results.csv",
                index=False,
            )

            pd.DataFrame(best_parameters).to_csv(
                RESULTS_DIR / "tuning_best_parameters.csv",
                index=False,
            )

            pd.DataFrame(validation_results).to_csv(
                RESULTS_DIR / "tuned_validation_metrics.csv",
                index=False,
            )

            predictions.to_csv(
                RESULTS_DIR / "tuned_validation_predictions.csv",
                index=False,
            )

    print("\n=== OPTIMIZACIÓN FINALIZADA ===")

    print("\nResultados ponderados por partida:")

    summary = pd.DataFrame(validation_results)

    summary = summary[
        summary["evaluation"] == "equal_match_weight"
    ]

    print(
        summary.sort_values("log_loss")[
            ["model", "accuracy", "roc_auc", "brier", "log_loss"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()