
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

DATASET = Path("data/processed/dataset_16_20.csv")
SPLITS = Path("data/processed/match_splits.csv")
RESULTS = Path("results")

RESULTS.mkdir(parents=True, exist_ok=True)


def match_weights(df):
    counts = df.groupby("match_id")["match_id"].transform("size")
    weights = 1.0 / counts.to_numpy(dtype=float)
    return weights / weights.mean()


def evaluate(y, probabilities, weights=None):
    predictions = (probabilities > 0.5).astype(int)

    return {
        "accuracy": accuracy_score(
            y, predictions, sample_weight=weights
        ),
        "roc_auc": roc_auc_score(
            y, probabilities, sample_weight=weights
        ),
        "brier": brier_score_loss(
            y, probabilities, sample_weight=weights
        ),
        "log_loss": log_loss(
            y, probabilities,
            sample_weight=weights,
            labels=[0, 1],
        ),
    }


def main():
    df = pd.read_csv(DATASET)
    splits = pd.read_csv(SPLITS)

    if splits["match_id"].duplicated().any():
        raise ValueError("Hay partidas duplicadas en los splits")

    if set(df["match_id"]) != set(splits["match_id"]):
        raise ValueError("Los splits no coinciden con el dataset")

    df = df.merge(
        splits[["match_id", "split"]],
        on="match_id",
        validate="many_to_one",
    )

    validation = df[df["split"] == "validation"].copy()

    if validation.empty:
        raise ValueError("No hay datos de validación")

    if validation["blue_win"].nunique() != 2:
        raise ValueError("Validación necesita ambas clases")

    if not np.isfinite(validation["gold_diff"]).all():
        raise ValueError("Hay valores de oro no válidos")

    print("=== BASELINE DE ORO ===")
    print("Partidas:", validation["match_id"].nunique())
    print("Observaciones:", len(validation))
    print("Conjunto de prueba: reservado")

    # Regla determinista:
    # Oro azul > oro rojo -> 1
    # Oro azul < oro rojo -> 0
    # Igualdad de oro -> 0.5
    validation["prob_gold"] = np.where(
        validation["gold_diff"] > 0,
        1.0,
        np.where(
            validation["gold_diff"] < 0,
            0.0,
            0.5,
        ),
    )

    y = validation["blue_win"].to_numpy()
    probabilities = validation["prob_gold"].to_numpy()

    weights = match_weights(validation)

    results = []

    for name, sample_weights in [
        ("per_observation", None),
        ("equal_match_weight", weights),
    ]:
        metrics = evaluate(
            y, probabilities, sample_weights
        )

        results.append({
            "model": "gold_rule",
            "evaluation": name,
            "n_features": 1,
            **metrics,
        })

        print(f"\n=== {name.upper()} ===")

        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

    results_df = pd.DataFrame(results)

    metrics_path = RESULTS / "gold_validation_metrics.csv"
    predictions_path = (
        RESULTS / "gold_validation_predictions.csv"
    )

    results_df.to_csv(metrics_path, index=False)

    validation[
        ["match_id", "minute", "blue_win",
         "gold_diff", "prob_gold"]
    ].to_csv(predictions_path, index=False)

    print("\n=== ARCHIVOS GENERADOS ===")
    print(metrics_path)
    print(predictions_path)


if __name__ == "__main__":
    main()
