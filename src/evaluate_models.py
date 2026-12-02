import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
)

from train_logistic import (
    DATASET,
    SPLITS,
    RESULTS_DIR,
    match_weights,
)


FIGURES_DIR = RESULTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

KEYS = ["match_id", "minute", "blue_win"]

PHASES = [
    ("early", 1, 14),
    ("mid", 15, 24),
    ("late", 25, np.inf),
]

PREDICTION_FILES = {
    "gold": "gold_validation_predictions.csv",
    "logistic": "logistic_validation_predictions.csv",
    "tree": "tree_validation_predictions.csv",
    "tuned": "tuned_validation_predictions.csv",
    "temporal": "temporal_validation_predictions.csv",
}

SELECTED_MODELS = {
    "gold_rule":
        "Baseline determinista",

    "logistic_gold_only":
        "Logística - Oro",

    "logistic_gold_interaction":
        "Logística - Interacción",

    "logistic_gold_temporal":
        "Logística - Oro temporal",

    "logistic_extended":
        "Logística - Ampliada",

    "random_forest_extended_temporal":
        "Random Forest - Temporal",

    "xgboost_extended_temporal":
        "XGBoost - Temporal",

    "lightgbm_extended_temporal":
        "LightGBM - Temporal",
}

MIN_MATCHES_PLOT = 30
N_CALIBRATION_BINS = 10
EXPECTED_MODELS = 39


def load_predictions():

    dataset = pd.read_csv(DATASET)
    splits = pd.read_csv(SPLITS)

    if splits["match_id"].duplicated().any():
        raise ValueError("Partidas duplicadas en splits")

    if set(dataset["match_id"]) != set(splits["match_id"]):
        raise ValueError("Los splits no coinciden con el dataset")

    validation = dataset.merge(
        splits[["match_id", "split"]],
        on="match_id",
        validate="many_to_one",
    )

    validation = validation[
        validation["split"] == "validation"
    ][KEYS].copy()

    if validation.empty:
        raise ValueError("Conjunto de validación vacío")

    if validation.duplicated(
        ["match_id", "minute"]
    ).any():
        raise ValueError("Observaciones duplicadas")

    expected = validation.set_index(KEYS).sort_index()

    combined = expected.copy()

    for family, filename in PREDICTION_FILES.items():

        path = RESULTS_DIR / filename

        if not path.exists():
            raise FileNotFoundError(path)

        predictions = pd.read_csv(path)

        if predictions.duplicated(
            ["match_id", "minute"]
        ).any():
            raise ValueError(
                f"Observaciones duplicadas: {filename}"
            )

        predictions = predictions.set_index(
            KEYS
        ).sort_index()

        if not predictions.index.equals(expected.index):
            raise ValueError(
                f"Las observaciones no coinciden: {filename}"
            )

        columns = [
            column for column in predictions.columns
            if column.startswith("prob_")
        ]

        if not columns:
            raise ValueError(
                f"No hay predicciones en {filename}"
            )

        if family == "gold" and len(columns) != 1:
            raise ValueError(
                "El baseline debe contener una columna de predicciones"
            )

        for column in columns:

            name = column.removeprefix("prob_")

            if family == "gold":
                name = "gold_rule"

            elif family == "logistic":
                name = f"logistic_{name}"

            if name in combined.columns:
                raise ValueError(
                    f"Modelo duplicado: {name}"
                )

            probabilities = predictions[column]

            if not np.isfinite(probabilities).all():
                raise ValueError(
                    f"Probabilidades no finitas: {name}"
                )

            if not probabilities.between(0, 1).all():
                raise ValueError(
                    f"Probabilidades inválidas: {name}"
                )

            combined[name] = probabilities

        print(
            f"Predicciones cargadas: {filename} "
            f"({len(columns)} modelos)"
        )

    return combined.reset_index()


def calculate_metrics(df, model):

    y = df["blue_win"].to_numpy()
    probabilities = df[model].to_numpy()

    weights = match_weights(df)

    # Criterio homogéneo de clasificación.
    predicted = (probabilities >= 0.5).astype(int)

    auc = np.nan

    if len(np.unique(y)) == 2:

        auc = roc_auc_score(
            y,
            probabilities,
            sample_weight=weights,
        )

    return {
        "matches": df["match_id"].nunique(),
        "observations": len(df),

        "accuracy": accuracy_score(
            y,
            predicted,
            sample_weight=weights,
        ),

        "roc_auc": auc,

        "brier": brier_score_loss(
            y,
            probabilities,
            sample_weight=weights,
        ),

        "log_loss": (
            np.nan if model == "gold_rule"
            else log_loss(
                y,
                probabilities,
                sample_weight=weights,
                labels=[0, 1],
            )
        ),
    }


def evaluate_global(df, models):

    results = []

    for model in models:

        results.append({
            "model": model,
            **calculate_metrics(df, model),
        })

    return pd.DataFrame(results)


def evaluate_phases(df, models):

    results = []

    for phase, first_minute, last_minute in PHASES:

        subset = df[
            (df["minute"] >= first_minute)
            & (df["minute"] <= last_minute)
        ]

        if subset.empty:
            continue

        for model in models:

            results.append({
                "phase": phase,
                "model": model,
                **calculate_metrics(subset, model),
            })

    return pd.DataFrame(results)


def evaluate_minutes(df, models):

    results = []

    for minute, subset in df.groupby("minute"):

        for model in models:

            results.append({
                "minute": int(minute),
                "model": model,
                **calculate_metrics(subset, model),
            })

    return pd.DataFrame(results)


def evaluate_calibration(df, models):

    results = []

    weights = match_weights(df)
    y = df["blue_win"].to_numpy()

    bin_edges = np.linspace(
        0, 1, N_CALIBRATION_BINS + 1
    )

    for model in models:

        # Excluir el baseline determinista.
        if model == "gold_rule":
            continue

        probabilities = df[model].to_numpy()

        bin_ids = np.digitize(
            probabilities,
            bin_edges[1:-1],
        )

        for bin_id in range(N_CALIBRATION_BINS):

            mask = bin_ids == bin_id

            if not mask.any():
                continue

            bin_weights = weights[mask]

            results.append({
                "model": model,
                "bin": bin_id,

                "bin_lower": bin_edges[bin_id],

                "bin_upper": bin_edges[bin_id + 1],

                "mean_probability": np.average(
                    probabilities[mask],
                    weights=bin_weights,
                ),

                "observed_frequency": np.average(
                    y[mask],
                    weights=bin_weights,
                ),

                "observations": int(mask.sum()),

                "weight_fraction": (
                    bin_weights.sum() / weights.sum()
                ),
            })

    return pd.DataFrame(results)


def calculate_ece(calibration):

    results = []

    for model, subset in calibration.groupby("model"):

        error = np.abs(
            subset["mean_probability"]
            - subset["observed_frequency"]
        )

        ece = (
            error * subset["weight_fraction"]
        ).sum()

        results.append({
            "model": model,
            "ece": ece,
        })

    return pd.DataFrame(results)


def plot_minute_metric(minutes, metric, ylabel):

    plt.figure(figsize=(11, 6))

    for model, label in SELECTED_MODELS.items():

        subset = minutes[
            (minutes["model"] == model)
            & (minutes["matches"] >= MIN_MATCHES_PLOT)
        ].sort_values("minute")

        if subset.empty:
            continue

        if metric == "log_loss" and model == "gold_rule":
            continue

        plt.plot(
            subset["minute"],
            subset[metric],
            label=label,
            linewidth=1.8,
        )

    plt.axvline(
        15,
        linestyle="--",
        color="gray",
        alpha=0.5,
    )

    plt.axvline(
        25,
        linestyle="--",
        color="gray",
        alpha=0.5,
    )

    plt.xlabel("Minuto de partida")
    plt.ylabel(ylabel)

    plt.title(
        f"Evolución temporal de {ylabel}"
    )

    plt.legend(fontsize=8)
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / f"{metric}_by_minute.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def plot_calibration(calibration):

    plt.figure(figsize=(8, 8))

    plt.plot(
        [0, 1],
        [0, 1],
        "--",
        color="black",
        label="Calibración perfecta",
    )

    for model, label in SELECTED_MODELS.items():

        subset = calibration[
            calibration["model"] == model
        ].sort_values("bin")

        if subset.empty:
            continue

        plt.plot(
            subset["mean_probability"],
            subset["observed_frequency"],
            marker="o",
            label=label,
        )

    plt.xlabel("Probabilidad media predicha")
    plt.ylabel("Frecuencia observada de victoria")
    plt.title("Curvas de calibración")

    plt.xlim(0, 1)
    plt.ylim(0, 1)

    plt.legend(fontsize=8)
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "calibration_curves.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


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
    plt.title("Partidas disponibles por minuto")

    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "matches_by_minute.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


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

    for model, label in SELECTED_MODELS.items():

        if model == "gold_rule":
            continue

        subset = phases[
            phases["model"] == model
        ]

        if subset.empty:
            continue

        subset = (
            subset.set_index("phase")
            .reindex(phase_order)
        )

        plt.plot(
            phase_labels,
            subset["log_loss"],
            marker="o",
            linewidth=1.8,
            label=label,
        )

    plt.xlabel("Fase de partida")
    plt.ylabel("Log-Loss")

    plt.title(
        "Comparación del rendimiento probabilístico por fase"
    )

    plt.legend(fontsize=8)
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "log_loss_by_phase.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def main():

    df = load_predictions()

    models = [
        column for column in df.columns
        if column not in KEYS
    ]

    print("\n=== EVALUACIÓN DE MODELOS ===")
    print("Partidas:", df["match_id"].nunique())
    print("Observaciones:", len(df))
    print("Modelos:", len(models))
    print("Conjunto de prueba: reservado")

    print(
        "Observaciones en minuto 0:",
        (df["minute"] == 0).sum(),
    )

    if len(models) != EXPECTED_MODELS:

        raise ValueError(
            f"Se esperaban {EXPECTED_MODELS} modelos, "
            f"pero se encontraron {len(models)}"
        )

    missing_models = set(SELECTED_MODELS) - set(models)

    if missing_models:
        raise ValueError(
            f"Faltan modelos seleccionados: {missing_models}"
        )

    # Evaluación global y temporal.
    global_results = evaluate_global(df, models)

    phases = evaluate_phases(df, models)

    minutes = evaluate_minutes(df, models)

    # Evaluación de calibración.
    calibration = evaluate_calibration(df, models)

    ece = calculate_ece(calibration)

    global_results = global_results.merge(
        ece,
        on="model",
        how="left",
    )

    # Guardado de resultados.
    global_results.to_csv(
        RESULTS_DIR / "all_validation_metrics.csv",
        index=False,
    )

    phases.to_csv(
        RESULTS_DIR / "all_phase_metrics.csv",
        index=False,
    )

    minutes.to_csv(
        RESULTS_DIR / "all_minute_metrics.csv",
        index=False,
    )

    calibration.to_csv(
        RESULTS_DIR / "calibration_bins.csv",
        index=False,
    )

    # Generación de gráficas temporales.
    for metric, ylabel in [
        ("accuracy", "Accuracy"),
        ("roc_auc", "ROC-AUC"),
        ("brier", "Brier Score"),
        ("log_loss", "Log-Loss"),
    ]:

        plot_minute_metric(
            minutes,
            metric,
            ylabel,
        )

    plot_calibration(calibration)

    plot_matches_by_minute(minutes)

    plot_phase_comparison(phases)

    # Resultados globales.
    print("\n=== RESULTADOS GLOBALES ===")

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

    # Mejores modelos por fase.
    print("\n=== EVALUACIÓN POR FASES ===")

    for phase, _, _ in PHASES:

        print(f"\n{phase.upper()}")

        subset = phases[
            phases["phase"] == phase
        ]

        print(
            subset.sort_values("log_loss").head(5)[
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

    # Comparación específica de los candidatos.
    print("\n=== MODELOS SELECCIONADOS POR FASE ===")

    selected_phases = phases[
        phases["model"].isin(SELECTED_MODELS)
    ].copy()

    print(
        selected_phases.pivot(
            index="model",
            columns="phase",
            values="log_loss",
        ).reindex(
            columns=["early", "mid", "late"]
        ).to_string()
    )

    print("\n=== ARCHIVOS GENERADOS ===")
    print("Resultados:", RESULTS_DIR)
    print("Figuras:", FIGURES_DIR)


if __name__ == "__main__":
    main()