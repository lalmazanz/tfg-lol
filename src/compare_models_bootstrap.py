import numpy as np
import pandas as pd

from train_logistic import RESULTS_DIR


RANDOM_STATE = 42
N_BOOTSTRAP = 10000
CONFIDENCE_LEVEL = 0.95

INPUT_PATH = (
    RESULTS_DIR / "candidate_validation_predictions.csv"
)

REFERENCE_MODEL = "hybrid_smooth"

COMPARISON_MODELS = [
    "hybrid_discrete",
    "logistic_gold_only",
    "logistic_gold_interaction",
    "logistic_gold_temporal",
    "logistic_extended_temporal",
    "random_forest_extended_temporal",
    "random_forest_extended_temporal_tuned",
]

METRICS = [
    "accuracy",
    "brier",
    "log_loss",
]


def calculate_match_metrics(df, model):

    y = df["blue_win"].to_numpy(dtype=float)
    probabilities = df[model].to_numpy(dtype=float)

    if not np.isfinite(probabilities).all():
        raise ValueError(f"Probabilidades no finitas: {model}")

    if not (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all():
        raise ValueError(f"Probabilidades inválidas: {model}")

    predicted = (probabilities >= 0.5).astype(int)

    # Evitar logaritmos de cero.
    epsilon = np.finfo(float).eps

    clipped = np.clip(
        probabilities,
        epsilon,
        1 - epsilon,
    )

    observations = pd.DataFrame({
        "match_id": df["match_id"],

        "accuracy": (predicted == y).astype(float),

        "brier": (probabilities - y) ** 2,

        "log_loss": -(
            y * np.log(clipped)
            + (1 - y) * np.log(1 - clipped)
        ),
    })

    # Cada partida tiene la misma importancia.
    return observations.groupby("match_id")[
        METRICS
    ].mean().sort_index()


def bootstrap_comparison(
    reference,
    candidate,
    bootstrap_indices,
    model_name,
):

    if not reference.index.equals(candidate.index):
        raise ValueError("Las partidas no coinciden")

    results = []

    alpha = 1 - CONFIDENCE_LEVEL

    for metric in METRICS:

        reference_values = reference[metric].to_numpy()

        candidate_values = candidate[metric].to_numpy()

        # Una diferencia positiva siempre favorece
        # al modelo híbrido de referencia.
        if metric == "accuracy":

            differences = (
                reference_values - candidate_values
            )

        else:

            differences = (
                candidate_values - reference_values
            )

        observed_difference = differences.mean()

        bootstrap_differences = (
            differences[bootstrap_indices].mean(axis=1)
        )

        lower, upper = np.quantile(
            bootstrap_differences,
            [alpha / 2, 1 - alpha / 2],
        )

        if lower > 0:

            interpretation = "favorece_hibrido"

        elif upper < 0:

            interpretation = "favorece_comparado"

        else:

            interpretation = "diferencia_no_concluyente"

        results.append({
            "reference": REFERENCE_MODEL,
            "comparison": model_name,
            "metric": metric,

            "reference_value":
                reference_values.mean(),

            "comparison_value":
                candidate_values.mean(),

            "difference":
                observed_difference,

            "ci_lower":
                lower,

            "ci_upper":
                upper,

            "bootstrap_fraction_favouring_reference":
                np.mean(bootstrap_differences > 0),

            "interpretation":
                interpretation,
        })

    return results


def main():

    df = pd.read_csv(INPUT_PATH)

    if df.duplicated(["match_id", "minute"]).any():
        raise ValueError("Observaciones duplicadas")

    if not df["blue_win"].isin([0, 1]).all():
        raise ValueError("Etiquetas inválidas")

    if not df.groupby("match_id")[
        "blue_win"
    ].nunique().eq(1).all():
        raise ValueError("Etiquetas inconsistentes por partida")

    required_columns = [
        REFERENCE_MODEL,
        *COMPARISON_MODELS,
    ]

    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(f"Faltan modelos: {missing}")

    reference = calculate_match_metrics(
        df,
        REFERENCE_MODEL,
    )

    n_matches = len(reference)

    rng = np.random.default_rng(RANDOM_STATE)

    # Los mismos remuestreos se utilizan para
    # todos los modelos y todas las métricas.
    bootstrap_indices = rng.integers(
        0,
        n_matches,
        size=(N_BOOTSTRAP, n_matches),
    )

    print("=== BOOTSTRAP PAREADO POR PARTIDA ===")
    print("Partidas:", n_matches)
    print("Observaciones:", len(df))
    print("Remuestreos:", N_BOOTSTRAP)
    print("Nivel de confianza:", CONFIDENCE_LEVEL)
    print("Modelo de referencia:", REFERENCE_MODEL)
    print("Conjunto de prueba: reservado")

    results = []

    for model in COMPARISON_MODELS:

        candidate = calculate_match_metrics(
            df,
            model,
        )

        comparison = bootstrap_comparison(
            reference,
            candidate,
            bootstrap_indices,
            model,
        )

        results.extend(comparison)

    results = pd.DataFrame(results)

    output_path = (
        RESULTS_DIR / "bootstrap_model_comparison.csv"
    )

    results.to_csv(output_path, index=False)

    for metric in METRICS:

        print(f"\n=== {metric.upper()} ===")

        subset = results[
            results["metric"] == metric
        ]

        print(
            subset[
                [
                    "comparison",
                    "difference",
                    "ci_lower",
                    "ci_upper",
                    "interpretation",
                ]
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}",
            )
        )

    print("\n=== ARCHIVO GENERADO ===")
    print(output_path)


if __name__ == "__main__":
    main()