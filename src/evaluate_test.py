import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from train_logistic import (
    SPLITS,
    RESULTS_DIR,
    MODELS_DIR,
    match_weights,
)

from train_temporal_models import (
    DATASET,
    CONFIGURATIONS,
)

from evaluate_models import (
    load_predictions,
    evaluate_global,
    evaluate_phases,
    evaluate_minutes,
    evaluate_calibration,
    calculate_ece,
)

from explain_hybrid_model import logistic_predict_proba


# ============================================================
# CONFIGURACIÓN
# ============================================================

OUTPUT_DIR = RESULTS_DIR / "test"
FIGURES_DIR = OUTPUT_DIR / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

KEYS = ["match_id", "minute", "blue_win"]

EXPECTED_TEST_MATCHES = 447
EXPECTED_TEST_OBSERVATIONS = 11995

MIN_MATCHES_PLOT = 30

MODELS = {
    "logistic_gold_only": {
        "features": ["gold_diff"],
        "type": "linear",
    },

    "logistic_gold_temporal": {
        "features": CONFIGURATIONS["gold_temporal"],
        "type": "linear",
    },

    "random_forest_extended_temporal": {
        "features": CONFIGURATIONS["extended_temporal"],
        "type": "tree",
    },

    "logistic_extended_temporal": {
        "features": CONFIGURATIONS["extended_temporal"],
        "type": "linear",
    },
}

CANDIDATES = {
    "gold_rule": "Baseline determinista",

    "logistic_gold_only":
        "Logística - Oro",

    "logistic_gold_temporal":
        "Logística - Oro temporal",

    "random_forest_extended_temporal":
        "Random Forest - Temporal",

    "logistic_extended_temporal":
        "Logística - Ampliada temporal",

    "hybrid_discrete":
        "Híbrido discreto",

    "hybrid_smooth":
        "Híbrido suave",
}

EARLY_MODEL = "logistic_gold_temporal"
MID_MODEL = "random_forest_extended_temporal"
LATE_MODEL = "logistic_extended_temporal"


# ============================================================
# CARGA Y VALIDACIÓN DE DATOS
# ============================================================

def load_test_data():

    df = pd.read_csv(DATASET)
    splits = pd.read_csv(SPLITS)

    if df.duplicated(["match_id", "minute"]).any():
        raise ValueError("Observaciones duplicadas")

    if splits["match_id"].duplicated().any():
        raise ValueError("Partidas duplicadas en splits")

    if set(df["match_id"]) != set(splits["match_id"]):
        raise ValueError("Los splits no coinciden")

    df["gold_time_interaction"] = (
        df["gold_diff"] * df["minute"]
    )

    df = df.merge(
        splits[["match_id", "split"]],
        on="match_id",
        validate="many_to_one",
    )

    train = df[df["split"] == "train"]
    validation = df[df["split"] == "validation"]

    test = df[
        df["split"] == "test"
    ].copy().reset_index(drop=True)

    train_matches = set(train["match_id"])
    validation_matches = set(validation["match_id"])
    test_matches = set(test["match_id"])

    if train_matches & test_matches:
        raise ValueError("Fuga entre train y test")

    if validation_matches & test_matches:
        raise ValueError("Fuga entre validation y test")

    if train_matches & validation_matches:
        raise ValueError("Fuga entre train y validation")

    if len(test_matches) != EXPECTED_TEST_MATCHES:
        raise ValueError("Número inesperado de partidas test")

    if len(test) != EXPECTED_TEST_OBSERVATIONS:
        raise ValueError("Número inesperado de observaciones test")

    if not test["blue_win"].isin([0, 1]).all():
        raise ValueError("Etiquetas inválidas")

    if not test.groupby("match_id")[
        "blue_win"
    ].nunique().eq(1).all():
        raise ValueError("Etiquetas inconsistentes por partida")

    return validation, test


# ============================================================
# BASELINE DETERMINISTA
# ============================================================

def predict_gold_rule(df):

    gold = df["gold_diff"].to_numpy()

    return np.select(
        [
            gold > 0,
            gold < 0,
        ],
        [
            1.0,
            0.0,
        ],
        default=0.5,
    )


def verify_baseline(validation):

    previous = load_predictions()

    expected = validation[
        KEYS + ["gold_diff"]
    ].merge(
        previous[KEYS + ["gold_rule"]],
        on=KEYS,
        validate="one_to_one",
    )

    if len(expected) != len(validation):
        raise ValueError(
            "Predicciones del baseline incompletas"
        )

    probabilities = predict_gold_rule(expected)

    if not np.allclose(
        probabilities,
        expected["gold_rule"],
        atol=1e-10,
        rtol=0,
    ):
        raise ValueError(
            "El baseline no coincide con el utilizado "
            "durante validación"
        )

    print("Baseline verificado correctamente")


# ============================================================
# PREDICCIONES INDIVIDUALES
# ============================================================

def predict_model(model, config, df):

    features = config["features"]

    X = df[features]

    if not np.isfinite(
        X.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Características no finitas"
        )

    if config["type"] == "linear":

        # Utilizamos el cálculo numéricamente controlado
        # que verificamos durante SHAP.
        probabilities = logistic_predict_proba(
            model,
            X,
        )

    else:

        positive_class = list(
            model.classes_
        ).index(1)

        probabilities = model.predict_proba(
            X
        )[:, positive_class]

    validate_probabilities(probabilities)

    return probabilities


def validate_probabilities(probabilities):

    probabilities = np.asarray(probabilities)

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Probabilidades no finitas"
        )

    if not (
        (probabilities >= -1e-12)
        & (probabilities <= 1 + 1e-12)
    ).all():
        raise ValueError(
            "Probabilidades fuera de rango"
        )


def generate_predictions(df, models):

    predictions = df[KEYS].copy()

    predictions["gold_rule"] = predict_gold_rule(df)

    for model_name, config in MODELS.items():

        print(
            f"Generando predicciones: {model_name}",
            flush=True,
        )

        probabilities = predict_model(
            models[model_name],
            config,
            df,
        )

        predictions[model_name] = probabilities

    # Híbrido discreto.
    minute = predictions["minute"].to_numpy()

    predictions["hybrid_discrete"] = np.select(
        [
            minute < 15,
            minute < 25,
        ],
        [
            predictions[EARLY_MODEL],
            predictions[MID_MODEL],
        ],
        default=predictions[LATE_MODEL],
    )

    # Híbrido suave.
    transition_early_mid = np.clip(
        (minute - 13) / 4,
        0,
        1,
    )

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

    if not np.allclose(
        weight_early + weight_mid + weight_late,
        1,
    ):
        raise ValueError(
            "Los pesos del híbrido no suman uno"
        )

    predictions["hybrid_smooth"] = (
        weight_early * predictions[EARLY_MODEL]
        + weight_mid * predictions[MID_MODEL]
        + weight_late * predictions[LATE_MODEL]
    )

    for model_name in CANDIDATES:

        validate_probabilities(
            predictions[model_name]
        )

    return predictions


# ============================================================
# VERIFICACIÓN DE REPRODUCIBILIDAD
# ============================================================

def verify_validation_predictions(
    validation,
    models,
):

    print("\n=== VERIFICACIÓN SOBRE VALIDACIÓN ===")

    generated = generate_predictions(
        validation,
        models,
    )

    previous = pd.read_csv(
        RESULTS_DIR /
        "candidate_validation_predictions.csv"
    )

    generated = generated.set_index(KEYS).sort_index()

    previous = previous.set_index(KEYS).sort_index()

    if not generated.index.equals(previous.index):
        raise ValueError(
            "Las observaciones de validación no coinciden"
        )

    checks = []

    for model_name in CANDIDATES:

        expected = previous[model_name].to_numpy()

        calculated = generated[model_name].to_numpy()

        error = np.max(
            np.abs(calculated - expected)
        )

        print(
            f"{model_name}: "
            f"error máximo = {error:.10f}"
        )

        if not np.allclose(
            calculated,
            expected,
            atol=1e-8,
            rtol=0,
        ):
            raise ValueError(
                f"Predicciones diferentes: {model_name}"
            )

        checks.append({
            "model": model_name,
            "max_prediction_error": error,
        })

    pd.DataFrame(checks).to_csv(
        OUTPUT_DIR /
        "prediction_reproducibility_checks.csv",
        index=False,
    )

    print(
        "Todos los modelos reproducen "
        "las predicciones originales"
    )


# ============================================================
# COMPARACIÓN VALIDACIÓN VS TEST
# ============================================================

def compare_validation_test(test_metrics):

    validation_metrics = pd.read_csv(
        RESULTS_DIR /
        "hybrid_comparison_metrics.csv"
    )

    metrics = [
        "accuracy",
        "roc_auc",
        "brier",
        "log_loss",
        "ece",
    ]

    comparison = validation_metrics[
        ["model"] + metrics
    ].merge(
        test_metrics[["model"] + metrics],
        on="model",
        suffixes=("_validation", "_test"),
        validate="one_to_one",
    )

    if set(comparison["model"]) != set(CANDIDATES):
        raise ValueError(
            "Comparación de candidatos incompleta"
        )

    for metric in metrics:

        comparison[f"{metric}_difference"] = (
            comparison[f"{metric}_test"]
            - comparison[f"{metric}_validation"]
        )

    comparison.to_csv(
        OUTPUT_DIR /
        "validation_test_comparison.csv",
        index=False,
    )

    return comparison


# ============================================================
# VISUALIZACIONES
# ============================================================

def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def plot_minute_metric(minutes, metric, ylabel):

    plt.figure(figsize=(11, 6))

    for model, label in CANDIDATES.items():

        if metric == "log_loss" and model == "gold_rule":
            continue

        subset = minutes[
            (minutes["model"] == model)
            & (
                minutes["matches"]
                >= MIN_MATCHES_PLOT
            )
        ].sort_values("minute")

        plt.plot(
            subset["minute"],
            subset[metric],
            label=label,
            linewidth=2.3 if model == "hybrid_smooth" else 1.4,
            linestyle="-" if model == "hybrid_smooth" else "--",
        )

    for boundary in [15, 25]:

        plt.axvline(
            boundary,
            color="gray",
            linestyle=":",
            alpha=0.6,
        )

    plt.xlabel("Minuto de partida")
    plt.ylabel(ylabel)

    plt.title(
        f"Evolución temporal de {ylabel} - Test"
    )

    plt.legend(fontsize=8)
    plt.grid(alpha=0.2)

    save_figure(
        f"test_{metric}_by_minute.png"
    )


def plot_calibration(calibration):

    plt.figure(figsize=(8, 8))

    plt.plot(
        [0, 1],
        [0, 1],
        "--",
        color="black",
        label="Calibración perfecta",
    )

    for model, label in CANDIDATES.items():

        if model == "gold_rule":
            continue

        subset = calibration[
            calibration["model"] == model
        ].sort_values("bin")

        plt.plot(
            subset["mean_probability"],
            subset["observed_frequency"],
            marker="o",
            label=label,
        )

    plt.xlabel("Probabilidad media predicha")
    plt.ylabel("Frecuencia observada de victoria")
    plt.title("Curvas de calibración - Test")

    plt.xlim(0, 1)
    plt.ylim(0, 1)

    plt.legend(fontsize=8)
    plt.grid(alpha=0.2)

    save_figure(
        "test_calibration_curves.png"
    )


def plot_phase_comparison(phases):

    plt.figure(figsize=(11, 6))

    phase_order = [
        "early",
        "mid",
        "late",
    ]

    phase_labels = [
        "Early game",
        "Mid game",
        "Late game",
    ]

    for model, label in CANDIDATES.items():

        if model == "gold_rule":
            continue

        subset = phases[
            phases["model"] == model
        ]

        subset = subset.set_index(
            "phase"
        ).reindex(phase_order)

        plt.plot(
            phase_labels,
            subset["log_loss"],
            marker="o",
            label=label,
            linewidth=2.3 if model == "hybrid_smooth" else 1.4,
        )

    plt.xlabel("Fase de partida")
    plt.ylabel("Log-Loss")

    plt.title(
        "Rendimiento probabilístico por fase - Test"
    )

    plt.legend(fontsize=8)
    plt.grid(alpha=0.2)

    save_figure(
        "test_log_loss_by_phase.png"
    )


def plot_matches_by_minute(minutes):

    counts = minutes[
        ["minute", "matches"]
    ].drop_duplicates().sort_values("minute")

    plt.figure(figsize=(10, 5))

    plt.plot(
        counts["minute"],
        counts["matches"],
    )

    plt.axhline(
        MIN_MATCHES_PLOT,
        linestyle="--",
        color="gray",
        label="Mínimo para gráficas de métricas",
    )

    plt.xlabel("Minuto de partida")
    plt.ylabel("Número de partidas")

    plt.title(
        "Partidas disponibles por minuto - Test"
    )

    plt.legend()
    plt.grid(alpha=0.2)

    save_figure(
        "test_matches_by_minute.png"
    )


def plot_validation_test(comparison):

    subset = comparison[
        comparison["model"] != "gold_rule"
    ].copy()

    subset = subset.sort_values(
        "log_loss_validation"
    )

    subset["label"] = subset["model"].map(
        CANDIDATES
    )

    table = subset.set_index("label")[
        [
            "log_loss_validation",
            "log_loss_test",
        ]
    ]

    table = table.rename(columns={
        "log_loss_validation": "Validación",
        "log_loss_test": "Test",
    })

    ax = table.plot(
        kind="barh",
        figsize=(10, 6),
    )

    ax.set_xlabel("Log-Loss")
    ax.set_ylabel("Modelo")

    ax.set_title(
        "Comparación entre validación y test"
    )

    ax.invert_yaxis()

    plt.grid(axis="x", alpha=0.2)

    save_figure(
        "validation_test_log_loss.png"
    )


# ============================================================
# EJECUCIÓN PRINCIPAL
# ============================================================

def main():

    print("=== EVALUACIÓN FINAL SOBRE TEST ===")

    validation, test = load_test_data()

    print("Partidas test:", test["match_id"].nunique())
    print("Observaciones test:", len(test))
    print("Modelos candidatos:", len(CANDIDATES))
    print("Reentrenamiento: NO")

    print("\nDistribución de victorias por partida:")

    match_results = test.groupby(
        "match_id"
    )["blue_win"].first()

    print(
        match_results.value_counts()
        .sort_index()
        .to_string()
    )

    print("\n=== CARGA DE MODELOS ===")

    models = {}

    for model_name in MODELS:

        models[model_name] = joblib.load(
            MODELS_DIR /
            f"{model_name}.joblib"
        )

        print("Modelo cargado:", model_name)

    # Comprobar que reproducimos exactamente
    # la metodología anterior antes de evaluar test.
    verify_baseline(validation)

    verify_validation_predictions(
        validation,
        models,
    )

    print("\n=== PREDICCIONES SOBRE TEST ===")

    predictions = generate_predictions(
        test,
        models,
    )

    predictions.to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False,
    )

    # Guardar también las características para
    # futuras comparaciones de partidas concretas.
    test.to_csv(
        OUTPUT_DIR / "test_dataset.csv",
        index=False,
    )

    model_names = list(CANDIDATES)

    print("\n=== CÁLCULO DE MÉTRICAS ===")

    global_results = evaluate_global(
        predictions,
        model_names,
    )

    phase_results = evaluate_phases(
        predictions,
        model_names,
    )

    minute_results = evaluate_minutes(
        predictions,
        model_names,
    )

    calibration = evaluate_calibration(
        predictions,
        model_names,
    )

    ece = calculate_ece(calibration)

    global_results = global_results.merge(
        ece,
        on="model",
        how="left",
    )

    global_results.to_csv(
        OUTPUT_DIR / "test_global_metrics.csv",
        index=False,
    )

    phase_results.to_csv(
        OUTPUT_DIR / "test_phase_metrics.csv",
        index=False,
    )

    minute_results.to_csv(
        OUTPUT_DIR / "test_minute_metrics.csv",
        index=False,
    )

    calibration.to_csv(
        OUTPUT_DIR / "test_calibration_bins.csv",
        index=False,
    )

    comparison = compare_validation_test(
        global_results
    )

    # Generación de gráficas.
    print("\n=== GENERACIÓN DE GRÁFICAS ===")

    for metric, ylabel in [
        ("accuracy", "Accuracy"),
        ("roc_auc", "ROC-AUC"),
        ("brier", "Brier Score"),
        ("log_loss", "Log-Loss"),
    ]:

        plot_minute_metric(
            minute_results,
            metric,
            ylabel,
        )

    plot_calibration(calibration)

    plot_phase_comparison(phase_results)

    plot_matches_by_minute(minute_results)

    plot_validation_test(comparison)

    # Resultados globales.
    print("\n=== RESULTADOS GLOBALES TEST ===")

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
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    # Resultados por fase.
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

    print("\n=== MEJORES MODELOS POR FASE ===")

    for phase in ["early", "mid", "late"]:

        subset = phase_results[
            phase_results["phase"] == phase
        ]

        print(f"\n{phase.upper()}")

        print(
            subset.sort_values("log_loss").head(3)[
                [
                    "model",
                    "matches",
                    "accuracy",
                    "roc_auc",
                    "brier",
                    "log_loss",
                ]
            ].to_string(index=False)
        )

    # Comparación validación y test.
    print("\n=== VALIDACIÓN VS TEST ===")

    print(
        comparison[
            [
                "model",
                "log_loss_validation",
                "log_loss_test",
                "log_loss_difference",
                "roc_auc_validation",
                "roc_auc_test",
            ]
        ].sort_values(
            "log_loss_validation"
        ).to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n=== EVALUACIÓN FINALIZADA ===")

    print("Resultados:", OUTPUT_DIR)
    print("Figuras:", FIGURES_DIR)
    print("Modelos reentrenados: 0")


if __name__ == "__main__":
    main()