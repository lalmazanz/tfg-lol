
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

PREDICTIONS_PATH = Path(
    "results/logistic_validation_predictions.csv"
)

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

PHASES = [
    ("early", 1, 14),
    ("mid", 15, 24),
    ("late", 25, float("inf"))
]

MODELS = {
    "basic": "prob_basic",
    "extended": "prob_extended"
}


def calculate_metrics(df, probability_column, weights=None):
    y = df["blue_win"].to_numpy()
    probabilities = df[probability_column].to_numpy()

    if len(np.unique(y)) < 2:
        auc = np.nan
    else:
        auc = roc_auc_score(
            y,
            probabilities,
            sample_weight=weights
        )

    return {
        "roc_auc": auc,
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


def match_weights(df):
    counts = df.groupby("match_id")["match_id"].transform(
        "size"
    )

    weights = 1.0 / counts.to_numpy(dtype=float)

    return weights / weights.mean()


def evaluate_phases(df):
    results = []

    for phase, first_minute, last_minute in PHASES:
        subset = df[
            (df["minute"] >= first_minute)
            & (df["minute"] <= last_minute)
        ].copy()

        if subset.empty:
            continue

        weights = match_weights(subset)

        for model, column in MODELS.items():
            for evaluation, sample_weights in [
                ("per_observation", None),
                ("equal_match_weight", weights)
            ]:
                metrics = calculate_metrics(
                    subset,
                    column,
                    sample_weights
                )

                results.append({
                    "phase": phase,
                    "model": model,
                    "evaluation": evaluation,
                    "matches": subset["match_id"].nunique(),
                    "observations": len(subset),
                    **metrics
                })

    return pd.DataFrame(results)


def evaluate_minutes(df):
    results = []

    for minute, subset in df.groupby("minute"):
        for model, column in MODELS.items():
            metrics = calculate_metrics(
                subset,
                column
            )

            results.append({
                "minute": int(minute),
                "model": model,
                "matches": subset["match_id"].nunique(),
                "observations": len(subset),
                **metrics
            })

    return pd.DataFrame(results)


def main():
    df = pd.read_csv(PREDICTIONS_PATH)

    required = [
        "match_id",
        "minute",
        "blue_win",
        "prob_basic",
        "prob_extended"
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Faltan columnas: {missing}"
        )

    if df[required].isna().any().any():
        raise ValueError(
            "Hay valores nulos en las predicciones"
        )

    if df.duplicated(["match_id", "minute"]).any():
        raise ValueError(
            "Hay observaciones duplicadas"
        )

    for column in MODELS.values():
        if not df[column].between(0, 1).all():
            raise ValueError(
                f"Probabilidades inválidas en {column}"
            )

    phase_results = evaluate_phases(df)
    minute_results = evaluate_minutes(df)

    phase_path = RESULTS_DIR / "logistic_phase_metrics.csv"
    minute_path = RESULTS_DIR / "logistic_minute_metrics.csv"

    phase_results.to_csv(phase_path, index=False)
    minute_results.to_csv(minute_path, index=False)

    print("\n=== EVALUACIÓN POR FASES ===")

    for phase, _, _ in PHASES:
        subset = phase_results[
            (phase_results["phase"] == phase)
            & (
                phase_results["evaluation"]
                == "equal_match_weight"
            )
        ]

        print(f"\n{phase.upper()}")

        if subset.empty:
            print("Sin observaciones")
            continue

        print(
            subset[
                [
                    "model",
                    "matches",
                    "observations",
                    "roc_auc",
                    "brier",
                    "log_loss"
                ]
            ].round(4).to_string(index=False)
        )

    print("\n=== EVALUACIÓN MINUTO A MINUTO ===")

    for model in MODELS:
        subset = minute_results[
            minute_results["model"] == model
        ]

        valid = subset[
            (subset["matches"] >= 20)
            & subset["roc_auc"].notna()
        ]

        print(f"\n{model.upper()}")
        print(
            "Minutos evaluables con al menos 20 partidas:",
            len(valid)
        )

        if not valid.empty:
            print(
                valid[
                    [
                        "minute",
                        "matches",
                        "roc_auc",
                        "brier",
                        "log_loss"
                    ]
                ].round(4).head(15).to_string(index=False)
            )

    print("\n=== ARCHIVOS GENERADOS ===")
    print(phase_path)
    print(minute_path)


if __name__ == "__main__":
    main()
