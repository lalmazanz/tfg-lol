import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from train_logistic import RESULTS_DIR


# ============================================================
# CONFIGURACIÓN
# ============================================================

RANDOM_STATE = 42
N_BOOTSTRAP = 10000
CONFIDENCE_LEVEL = 0.95
ALPHA = 1 - CONFIDENCE_LEVEL

OUTPUT_DIR = RESULTS_DIR / "test"
FIGURES_DIR = OUTPUT_DIR / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

INPUT_PATH = OUTPUT_DIR / "test_predictions.csv"

METRICS = [
    "accuracy",
    "brier",
    "log_loss",
]

PHASES = {
    "global": (1, np.inf),
    "early": (1, 14),
    "mid": (15, 24),
    "late": (25, np.inf),
}

COMPARISONS = [
    ("hybrid_smooth", "hybrid_discrete"),

    ("hybrid_smooth", "logistic_gold_temporal"),

    ("hybrid_smooth", "logistic_extended_temporal"),

    ("hybrid_smooth", "random_forest_extended_temporal"),

    ("logistic_extended_temporal", "gold_rule"),

    ("logistic_extended_temporal", "logistic_gold_only"),

    ("logistic_extended_temporal", "logistic_gold_temporal"),

    ("random_forest_extended_temporal", "logistic_gold_only"),

    ("logistic_gold_temporal", "logistic_gold_only"),
]

MODEL_LABELS = {
    "gold_rule": "Baseline",
    "logistic_gold_only": "Gold Only",
    "logistic_gold_temporal": "Gold Temporal",
    "logistic_extended_temporal": "Extended Temporal",
    "random_forest_extended_temporal": "Random Forest",
    "hybrid_discrete": "Híbrido discreto",
    "hybrid_smooth": "Híbrido suave",
}


# ============================================================
# VALIDACIÓN DE DATOS
# ============================================================

def validate_data(df):

    if df.duplicated(["match_id", "minute"]).any():
        raise ValueError("Observaciones duplicadas")

    if df["match_id"].nunique() != 447:
        raise ValueError("Número inesperado de partidas")

    if len(df) != 11995:
        raise ValueError("Número inesperado de observaciones")

    if not df["blue_win"].isin([0, 1]).all():
        raise ValueError("Etiquetas inválidas")

    if not df.groupby("match_id")[
        "blue_win"
    ].nunique().eq(1).all():
        raise ValueError("Etiquetas inconsistentes por partida")

    required_models = {
        model
        for comparison in COMPARISONS
        for model in comparison
    }

    missing = required_models - set(df.columns)

    if missing:
        raise ValueError(f"Faltan modelos: {missing}")

    for model in required_models:

        probabilities = df[model].to_numpy(dtype=float)

        if not np.isfinite(probabilities).all():
            raise ValueError(
                f"Probabilidades no finitas: {model}"
            )

        if not (
            (probabilities >= 0)
            & (probabilities <= 1)
        ).all():
            raise ValueError(
                f"Probabilidades inválidas: {model}"
            )


# ============================================================
# MÉTRICAS POR PARTIDA
# ============================================================

def calculate_match_metrics(df, model):

    y = df["blue_win"].to_numpy(dtype=float)

    probabilities = df[model].to_numpy(dtype=float)

    predicted = (probabilities >= 0.5).astype(int)

    observations = pd.DataFrame({
        "match_id": df["match_id"].to_numpy(),

        "accuracy": (
            predicted == y
        ).astype(float),

        "brier": (
            probabilities - y
        ) ** 2,
    })

    # Mantener el criterio anterior:
    # no calcular Log-Loss para el baseline determinista.
    if model != "gold_rule":

        epsilon = np.finfo(float).eps

        clipped = np.clip(
            probabilities,
            epsilon,
            1 - epsilon,
        )

        observations["log_loss"] = -(
            y * np.log(clipped)
            + (1 - y) * np.log(1 - clipped)
        )

    else:

        observations["log_loss"] = np.nan

    return observations.groupby(
        "match_id"
    )[METRICS].mean().sort_index()


# ============================================================
# BOOTSTRAP PAREADO
# ============================================================

def bootstrap_comparison(
    reference,
    candidate,
    reference_name,
    candidate_name,
    phase,
    bootstrap_indices,
):

    if not reference.index.equals(candidate.index):
        raise ValueError("Las partidas no coinciden")

    results = []

    for metric in METRICS:

        reference_values = reference[metric].to_numpy()

        candidate_values = candidate[metric].to_numpy()

        if (
            np.isnan(reference_values).any()
            or np.isnan(candidate_values).any()
        ):
            continue

        # Una diferencia positiva favorece siempre
        # al modelo de referencia.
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
            [ALPHA / 2, 1 - ALPHA / 2],
        )

        # Distribución bootstrap centrada bajo H0:
        # diferencia media igual a cero.
        centered = (
            bootstrap_differences
            - observed_difference
        )

        p_value = (
            np.sum(
                np.abs(centered)
                >= abs(observed_difference)
            ) + 1
        ) / (len(centered) + 1)

        if lower > 0:

            interpretation = "favorece_referencia"

        elif upper < 0:

            interpretation = "favorece_comparado"

        else:

            interpretation = "no_concluyente"

        results.append({
            "phase": phase,

            "reference": reference_name,

            "comparison": candidate_name,

            "metric": metric,

            "matches": len(reference),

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

            "p_value":
                p_value,

            "bootstrap_fraction_favouring_reference":
                np.mean(bootstrap_differences > 0),

            "interpretation":
                interpretation,
        })

    return results


# ============================================================
# CORRECCIÓN DE HOLM
# ============================================================

def holm_adjust(p_values):

    p_values = np.asarray(
        p_values,
        dtype=float,
    )

    n = len(p_values)

    order = np.argsort(p_values)

    sorted_p = p_values[order]

    adjusted_sorted = (
        sorted_p * (n - np.arange(n))
    )

    adjusted_sorted = np.maximum.accumulate(
        adjusted_sorted
    )

    adjusted_sorted = np.minimum(
        adjusted_sorted,
        1,
    )

    adjusted = np.empty(n)

    adjusted[order] = adjusted_sorted

    return adjusted


def apply_multiple_testing_correction(results):

    results = results.copy()

    results["p_value_holm"] = np.nan

    results["significant_holm"] = pd.Series(
        pd.NA,
        index=results.index,
        dtype="boolean",
    )

    # Familia de comparaciones de Log-Loss global.
    mask = (
        (results["phase"] == "global")
        & (results["metric"] == "log_loss")
    )

    adjusted = holm_adjust(
        results.loc[mask, "p_value"]
    )

    results.loc[
        mask,
        "p_value_holm"
    ] = adjusted

    results.loc[
        mask,
        "significant_holm"
    ] = adjusted < ALPHA

    return results


# ============================================================
# VISUALIZACIONES
# ============================================================

def plot_confidence_intervals(results):

    subset = results[
        (results["phase"] == "global")
        & (results["metric"] == "log_loss")
    ].copy()

    subset["label"] = (
        subset["reference"].map(MODEL_LABELS)
        + " vs "
        + subset["comparison"].map(MODEL_LABELS)
    )

    subset = subset.sort_values(
        "difference"
    ).reset_index(drop=True)

    plt.figure(figsize=(12, 7))

    for index, row in subset.iterrows():

        significant = (
            row["significant_holm"] == True
        )

        color = (
            "tab:blue"
            if significant
            else "gray"
        )

        plt.errorbar(
            row["difference"],
            index,

            xerr=[[
                max(
                    0,
                    row["difference"] - row["ci_lower"]
                )
            ], [
                max(
                    0,
                    row["ci_upper"] - row["difference"]
                )
            ]],

            fmt="o",
            color=color,
            capsize=4,
        )

    plt.axvline(
        0,
        color="black",
        linestyle="--",
        alpha=0.7,
    )

    plt.yticks(
        np.arange(len(subset)),
        subset["label"],
    )

    plt.xlabel(
        "Diferencia de Log-Loss "
        "(positivo: favorece referencia)"
    )

    plt.title(
        "Bootstrap pareado sobre test\n"
        "Intervalos de confianza del 95 %"
    )

    plt.grid(axis="x", alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR /
        "test_bootstrap_log_loss.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def plot_gold_comparison_by_phase(results):

    subset = results[
        (
            results["reference"]
            == "logistic_extended_temporal"
        )
        & (
            results["comparison"]
            == "logistic_gold_only"
        )
        & (results["metric"] == "log_loss")
    ].copy()

    phase_order = [
        "global",
        "early",
        "mid",
        "late",
    ]

    subset = subset.set_index(
        "phase"
    ).reindex(phase_order)

    differences = subset[
        "difference"
    ].to_numpy()

    lower = subset[
        "ci_lower"
    ].to_numpy()

    upper = subset[
        "ci_upper"
    ].to_numpy()

    plt.figure(figsize=(9, 5))

    plt.errorbar(
        differences,
        np.arange(len(subset)),

        xerr=[
            np.maximum(0, differences - lower),
            np.maximum(0, upper - differences),
        ],

        fmt="o",
        capsize=5,
    )

    plt.axvline(
        0,
        linestyle="--",
        color="black",
    )

    plt.yticks(
        np.arange(len(subset)),
        [
            "Global",
            "Early game",
            "Mid game",
            "Late game",
        ],
    )

    plt.gca().invert_yaxis()

    plt.xlabel(
        "Reducción de Log-Loss "
        "respecto a Gold Only"
    )

    plt.title(
        "Modelo multivariable frente al modelo económico\n"
        "Intervalos de confianza del 95 %"
    )

    plt.grid(axis="x", alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR /
        "test_bootstrap_gold_comparison_by_phase.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# EJECUCIÓN PRINCIPAL
# ============================================================

def main():

    df = pd.read_csv(INPUT_PATH)

    validate_data(df)

    print("=== BOOTSTRAP FINAL SOBRE TEST ===")

    print("Partidas:", df["match_id"].nunique())
    print("Observaciones:", len(df))
    print("Remuestreos:", N_BOOTSTRAP)
    print("Nivel de confianza:", CONFIDENCE_LEVEL)

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    all_results = []

    required_models = {
        model
        for comparison in COMPARISONS
        for model in comparison
    }

    for phase, (start, end) in PHASES.items():

        subset = df[
            (df["minute"] >= start)
            & (df["minute"] <= end)
        ].copy()

        if subset.empty:
            raise ValueError(
                f"Fase vacía: {phase}"
            )

        n_matches = subset[
            "match_id"
        ].nunique()

        print(f"\n=== {phase.upper()} ===")

        print("Partidas:", n_matches)
        print("Observaciones:", len(subset))

        match_metrics = {
            model: calculate_match_metrics(
                subset,
                model,
            )
            for model in required_models
        }

        # Los mismos remuestreos se utilizan para
        # todos los modelos dentro de cada fase.
        bootstrap_indices = rng.integers(
            0,
            n_matches,
            size=(N_BOOTSTRAP, n_matches),
        )

        for reference, candidate in COMPARISONS:

            results = bootstrap_comparison(
                match_metrics[reference],
                match_metrics[candidate],
                reference,
                candidate,
                phase,
                bootstrap_indices,
            )

            all_results.extend(results)

        print("Comparaciones completadas")

    results = pd.DataFrame(all_results)

    results = apply_multiple_testing_correction(
        results
    )

    results.to_csv(
        OUTPUT_DIR /
        "test_bootstrap_comparison.csv",
        index=False,
    )

    # Resultados globales.
    for metric in METRICS:

        print(f"\n=== GLOBAL: {metric.upper()} ===")

        subset = results[
            (results["phase"] == "global")
            & (results["metric"] == metric)
        ]

        columns = [
            "reference",
            "comparison",
            "difference",
            "ci_lower",
            "ci_upper",
            "p_value",
        ]

        if metric == "log_loss":

            columns.extend([
                "p_value_holm",
                "significant_holm",
            ])

        columns.append("interpretation")

        print(
            subset[columns].to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}",
            )
        )

    # Comparación específica frente al oro.
    print(
        "\n=== EXTENDED TEMPORAL VS GOLD ONLY ==="
    )

    subset = results[
        (
            results["reference"]
            == "logistic_extended_temporal"
        )
        & (
            results["comparison"]
            == "logistic_gold_only"
        )
        & (results["metric"] == "log_loss")
    ]

    print(
        subset[
            [
                "phase",
                "matches",
                "difference",
                "ci_lower",
                "ci_upper",
                "p_value",
                "interpretation",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print(
        "\n=== EXTENDED TEMPORAL VS GOLD TEMPORAL ==="
    )

    subset = results[
        (
            results["reference"]
            == "logistic_extended_temporal"
        )
        & (
            results["comparison"]
            == "logistic_gold_temporal"
        )
        & (results["metric"] == "log_loss")
    ]

    print(
        subset[
            [
                "phase",
                "matches",
                "difference",
                "ci_lower",
                "ci_upper",
                "p_value",
                "interpretation",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    plot_confidence_intervals(results)

    plot_gold_comparison_by_phase(results)

    print("\n=== BOOTSTRAP FINALIZADO ===")

    print(
        "Resultados:",
        OUTPUT_DIR /
        "test_bootstrap_comparison.csv",
    )

    print("Figuras:", FIGURES_DIR)

    print("Modelos reentrenados: 0")


if __name__ == "__main__":
    main()