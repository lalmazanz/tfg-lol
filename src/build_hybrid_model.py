import numpy as np
import pandas as pd

from evaluate_models import (
    load_predictions,
    evaluate_global,
    evaluate_phases,
    evaluate_calibration,
    calculate_ece,
    RESULTS_DIR,
    KEYS,
    PREDICTION_FILES,
)


EARLY_MODEL = "logistic_gold_temporal"
MID_MODEL = "random_forest_extended_temporal"
LATE_MODEL = "logistic_extended_temporal"

DISCRETE_MODEL = "hybrid_discrete"
SMOOTH_MODEL = "hybrid_smooth"

CANDIDATES = [
    "gold_rule",
    "logistic_gold_only",
    "logistic_gold_interaction",
    "logistic_gold_temporal",
    "logistic_extended_temporal",
    "random_forest_extended_temporal",
    "random_forest_extended_temporal_tuned",
    DISCRETE_MODEL,
    SMOOTH_MODEL,
]


def build_discrete_hybrid(df):

    minute = df["minute"].to_numpy()

    return np.select(
        [
            minute < 15,
            minute < 25,
        ],
        [
            df[EARLY_MODEL],
            df[MID_MODEL],
        ],
        default=df[LATE_MODEL],
    )


def build_smooth_hybrid(df):

    minute = df["minute"].to_numpy(dtype=float)

    # Transición early -> mid entre 13 y 17.
    transition_early_mid = np.clip(
        (minute - 13) / 4,
        0,
        1,
    )

    # Transición mid -> late entre 23 y 27.
    transition_mid_late = np.clip(
        (minute - 23) / 4,
        0,
        1,
    )

    weight_early = 1 - transition_early_mid

    weight_mid = (
        transition_early_mid
        * (1 - transition_mid_late)
    )

    weight_late = transition_mid_late

    weights_sum = (
        weight_early
        + weight_mid
        + weight_late
    )

    if not np.allclose(weights_sum, 1):
        raise ValueError(
            "Los pesos no suman uno"
        )

    probabilities = (
        weight_early * df[EARLY_MODEL].to_numpy()
        + weight_mid * df[MID_MODEL].to_numpy()
        + weight_late * df[LATE_MODEL].to_numpy()
    )

    return probabilities


def evaluate_transitions(df):

    results = []

    for boundary, previous_model, next_model in [
        (15, EARLY_MODEL, MID_MODEL),
        (25, MID_MODEL, LATE_MODEL),
    ]:

        subset = df[
            df["minute"] == boundary
        ].copy()

        if subset.empty:
            continue

        # Diferencia atribuible exclusivamente
        # al cambio de modelo en el mismo instante.
        discrete_difference = np.abs(
            subset[next_model]
            - subset[previous_model]
        )

        smooth_difference = np.abs(
            subset[SMOOTH_MODEL]
            - subset[previous_model]
        )

        results.append({
            "minute": boundary,
            "matches": subset["match_id"].nunique(),

            "discrete_mean_difference":
                discrete_difference.mean(),

            "discrete_max_difference":
                discrete_difference.max(),

            "smooth_mean_difference":
                smooth_difference.mean(),

            "smooth_max_difference":
                smooth_difference.max(),
        })

    return pd.DataFrame(results)


def main():

    # Incorporar el último Random Forest optimizado.
    PREDICTION_FILES["rf_temporal_tuned"] = (
        "rf_temporal_tuned_predictions.csv"
    )

    df = load_predictions()

    print("\n=== MODELOS HÍBRIDOS ===")

    print("Partidas:", df["match_id"].nunique())
    print("Observaciones:", len(df))
    print("Conjunto de prueba: reservado")

    print("\nModelos por fase:")
    print("Early:", EARLY_MODEL)
    print("Mid:", MID_MODEL)
    print("Late:", LATE_MODEL)

    # Construcción de los dos híbridos.
    df[DISCRETE_MODEL] = build_discrete_hybrid(df)

    df[SMOOTH_MODEL] = build_smooth_hybrid(df)

    for model in [DISCRETE_MODEL, SMOOTH_MODEL]:

        probabilities = df[model]

        if not np.isfinite(probabilities).all():
            raise ValueError(
                f"Probabilidades no finitas: {model}"
            )

        if not probabilities.between(0, 1).all():
            raise ValueError(
                f"Probabilidades inválidas: {model}"
            )

    # Evaluación global de los candidatos.
    global_results = evaluate_global(
        df,
        CANDIDATES,
    )

    # Evaluación por fases.
    phase_results = evaluate_phases(
        df,
        CANDIDATES,
    )

    # Evaluación de calibración.
    calibration = evaluate_calibration(
        df,
        CANDIDATES,
    )

    ece = calculate_ece(calibration)

    global_results = global_results.merge(
        ece,
        on="model",
        how="left",
    )

    # Análisis de las transiciones.
    transitions = evaluate_transitions(df)

    # Guardado de predicciones híbridas.
    predictions = df[
        KEYS + [
            DISCRETE_MODEL,
            SMOOTH_MODEL,
        ]
    ].copy()

    predictions = predictions.rename(columns={
        DISCRETE_MODEL: f"prob_{DISCRETE_MODEL}",
        SMOOTH_MODEL: f"prob_{SMOOTH_MODEL}",
    })

    predictions.to_csv(
        RESULTS_DIR / "hybrid_validation_predictions.csv",
        index=False,
    )

    # Guardado de las predicciones de los candidatos.
    df[KEYS + CANDIDATES].to_csv(
        RESULTS_DIR / "candidate_validation_predictions.csv",
        index=False,
    )

    # Guardado de métricas.
    global_results.to_csv(
        RESULTS_DIR / "hybrid_comparison_metrics.csv",
        index=False,
    )

    phase_results.to_csv(
        RESULTS_DIR / "hybrid_phase_metrics.csv",
        index=False,
    )

    calibration.to_csv(
        RESULTS_DIR / "hybrid_calibration_bins.csv",
        index=False,
    )

    transitions.to_csv(
        RESULTS_DIR / "hybrid_transition_metrics.csv",
        index=False,
    )

    # Resultados en terminal.
    print("\n=== COMPARACIÓN GLOBAL ===")

    print(
        global_results.sort_values("log_loss")[
            [
                "model",
                "accuracy",
                "roc_auc",
                "brier",
                "log_loss",
                "ece",
            ]
        ].to_string(index=False)
    )

    print("\n=== LOG-LOSS POR FASE ===")

    print(
        phase_results.pivot(
            index="model",
            columns="phase",
            values="log_loss",
        ).reindex(
            columns=["early", "mid", "late"]
        ).to_string()
    )

    print("\n=== ANÁLISIS DE TRANSICIONES ===")

    print(
        transitions.to_string(index=False)
    )

    print("\n=== ARCHIVOS GENERADOS ===")
    print("hybrid_validation_predictions.csv")
    print("candidate_validation_predictions.csv")
    print("hybrid_comparison_metrics.csv")
    print("hybrid_phase_metrics.csv")
    print("hybrid_calibration_bins.csv")
    print("hybrid_transition_metrics.csv")


if __name__ == "__main__":
    main()