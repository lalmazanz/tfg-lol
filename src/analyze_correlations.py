import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from train_logistic import (
    SPLITS,
    RESULTS_DIR,
    BASIC_FEATURES,
    EXTENDED_FEATURES,
)

from train_temporal_models import (
    DATASET,
    CONFIGURATIONS,
)


# ============================================================
# CONFIGURACIÓN
# ============================================================

OUTPUT_DIR = RESULTS_DIR / "correlations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = CONFIGURATIONS["extended_temporal"]

MIN_MATCHES = 30

PHASES = {
    "global": (1, np.inf),
    "early": (1, 14),
    "mid": (15, 24),
    "late": (25, np.inf),
}

PHASE_LABELS = {
    "global": "Global",
    "early": "Early game",
    "mid": "Mid game",
    "late": "Late game",
}

GOLD_COMPARISONS = [
    "gold_diff_pct",
    "xp_diff",
    "cs_diff",
    "kill_diff",
    "tower_diff",
    "dragon_diff",
    "baron_diff",
    "inhibitor_diff",
    "herald_diff",
    "horde_diff",
]

TEMPORAL_COMPARISONS = [
    "gold_diff_change_3m",
    "gold_diff_change_5m",
    "xp_diff_change_5m",
    "kill_diff_change_5m",
    "tower_diff_change_5m",
    "dragon_diff_change_5m",
    "gold_diff_max_so_far",
    "gold_diff_min_so_far",
    "gold_diff_from_peak",
]

FEATURE_LABELS = {
    "minute": "Minuto",
    "gold_diff": "Oro",
    "gold_diff_pct": "Oro relativo",
    "xp_diff": "Experiencia",
    "cs_diff": "Farmeo",
    "kill_diff": "Eliminaciones",
    "tower_diff": "Torres",
    "dragon_diff": "Dragones",
    "baron_diff": "Barones",
    "herald_diff": "Heraldos",
    "horde_diff": "Larvas",
    "inhibitor_diff": "Inhibidores",
}


# ============================================================
# CARGA DE DATOS
# ============================================================

def load_training_data():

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
    ].copy().reset_index(drop=True)

    if train["match_id"].nunique() != 2083:
        raise ValueError("Número inesperado de partidas")

    if len(train) != 53829:
        raise ValueError("Número inesperado de observaciones")

    if not np.isfinite(
        train[FEATURES].to_numpy(dtype=float)
    ).all():
        raise ValueError("Características no finitas")

    return train


# ============================================================
# MATRICES DE CORRELACIÓN
# ============================================================

def calculate_correlations(df):

    matrices = {}
    supports = []

    for phase, (start, end) in PHASES.items():

        subset = df[
            (df["minute"] >= start)
            & (df["minute"] <= end)
        ]

        if subset.empty:
            raise ValueError(f"Fase vacía: {phase}")

        correlation = subset[FEATURES].corr(
            method="spearman"
        )

        matrices[phase] = correlation

        correlation.to_csv(
            OUTPUT_DIR / f"correlation_{phase}.csv"
        )

        supports.append({
            "phase": phase,
            "matches": subset["match_id"].nunique(),
            "observations": len(subset),
        })

        print(f"\n=== {phase.upper()} ===")

        print(
            "Partidas:",
            subset["match_id"].nunique(),
        )

        print("Observaciones:", len(subset))

        print("\nCorrelación con la diferencia de oro:")

        print(
            correlation["gold_diff"]
            .drop("gold_diff")
            .sort_values(ascending=False)
            .to_string(
                float_format=lambda x: f"{x:.6f}"
            )
        )

    pd.DataFrame(supports).to_csv(
        OUTPUT_DIR / "correlation_support.csv",
        index=False,
    )

    return matrices


# ============================================================
# CORRELACIONES POR MINUTO
# ============================================================

def calculate_minute_correlations(df):

    results = []

    for minute, subset in df.groupby("minute"):

        n_matches = subset["match_id"].nunique()

        # Evitar calcular correlaciones con
        # un soporte demasiado reducido.
        if n_matches < MIN_MATCHES:
            continue

        for feature in GOLD_COMPARISONS:

            # Una correlación no está definida
            # cuando alguna variable es constante.
            if (
                subset["gold_diff"].nunique() < 2
                or subset[feature].nunique() < 2
            ):

                correlation = np.nan

            else:

                correlation = subset["gold_diff"].corr(
                    subset[feature],
                    method="spearman",
                )

            results.append({
                "minute": int(minute),
                "feature": feature,
                "matches": n_matches,
                "spearman_correlation": correlation,
            })

    result = pd.DataFrame(results)

    result.to_csv(
        OUTPUT_DIR / "gold_correlations_by_minute.csv",
        index=False,
    )

    return result


# ============================================================
# COMPARACIÓN ENTRE FASES
# ============================================================

def compare_gold_correlations(matrices):

    results = []

    comparisons = (
        GOLD_COMPARISONS
        + TEMPORAL_COMPARISONS
    )

    for feature in comparisons:

        row = {
            "feature": feature,
        }

        for phase, matrix in matrices.items():

            row[phase] = matrix.loc[
                "gold_diff",
                feature,
            ]

        results.append(row)

    result = pd.DataFrame(results)

    result = result.sort_values(
        "global",
        ascending=False,
    )

    result.to_csv(
        OUTPUT_DIR / "gold_correlations_by_phase.csv",
        index=False,
    )

    return result


# ============================================================
# DETECCIÓN DE REDUNDANCIA
# ============================================================

def identify_high_correlations(matrix):

    results = []

    for i, feature_a in enumerate(matrix.columns):

        for feature_b in matrix.columns[i + 1:]:

            correlation = matrix.loc[
                feature_a,
                feature_b,
            ]

            if pd.isna(correlation):
                continue

            if abs(correlation) >= 0.80:

                results.append({
                    "feature_a": feature_a,
                    "feature_b": feature_b,
                    "spearman_correlation": correlation,
                    "absolute_correlation": abs(correlation),
                })

    result = pd.DataFrame(
        results,
        columns=[
            "feature_a",
            "feature_b",
            "spearman_correlation",
            "absolute_correlation",
        ],
    )

    result = result.sort_values(
        "absolute_correlation",
        ascending=False,
    )

    result.to_csv(
        OUTPUT_DIR / "high_correlations.csv",
        index=False,
    )

    return result


# ============================================================
# VISUALIZACIONES
# ============================================================

def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def plot_correlation_matrix(
    matrix,
    phase,
    features,
    suffix,
    annotate=False,
):

    matrix = matrix.loc[
        features,
        features,
    ]

    size = 10 if len(features) <= 12 else 15

    fig, ax = plt.subplots(
        figsize=(size, size),
    )

    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#E0E0E0")

    image = ax.imshow(
        matrix.to_numpy(),
        cmap=cmap,
        vmin=-1,
        vmax=1,
    )

    labels = [
        FEATURE_LABELS.get(feature, feature)
        for feature in features
    ]

    ax.set_xticks(
        np.arange(len(features))
    )

    ax.set_yticks(
        np.arange(len(features))
    )

    ax.set_xticklabels(
        labels,
        rotation=45,
        ha="right",
        fontsize=8,
    )

    ax.set_yticklabels(
        labels,
        fontsize=8,
    )

    if annotate:

        for i in range(len(features)):

            for j in range(len(features)):

                value = matrix.iloc[i, j]

                if pd.isna(value):
                    label = "—"
                    color = "black"

                else:
                    label = f"{value:.2f}"
                    color = (
                        "white"
                        if abs(value) > 0.65
                        else "black"
                    )

                ax.text(
                    j,
                    i,
                    label,
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=8,
                )

    colorbar = fig.colorbar(
        image,
        ax=ax,
        fraction=0.046,
        pad=0.04,
    )

    colorbar.set_label(
        "Correlación de Spearman"
    )

    ax.set_title(
        "Matriz de correlación\n"
        f"{PHASE_LABELS[phase]}"
    )

    save_figure(
        f"correlation_{phase}_{suffix}.png"
    )


def plot_gold_correlations_by_phase(comparison):

    selected_features = [
        "xp_diff",
        "cs_diff",
        "kill_diff",
        "tower_diff",
        "dragon_diff",
        "baron_diff",
        "inhibitor_diff",
    ]

    data = comparison.set_index(
        "feature"
    ).reindex(selected_features)

    data = data[
        ["early", "mid", "late"]
    ]

    data.index = [
        FEATURE_LABELS.get(feature, feature)
        for feature in data.index
    ]

    data = data.rename(
        columns=PHASE_LABELS
    )

    ax = data.plot(
        kind="barh",
        figsize=(10, 7),
    )

    ax.invert_yaxis()

    ax.axvline(
        0,
        color="black",
        linewidth=0.8,
    )

    ax.set_xlim(-1, 1)

    ax.set_xlabel(
        "Correlación de Spearman con el oro"
    )

    ax.set_ylabel("Característica")

    ax.set_title(
        "Correlación con la diferencia de oro por fases"
    )

    ax.legend(title="Fase")

    plt.grid(axis="x", alpha=0.2)

    save_figure(
        "gold_correlations_by_phase.png"
    )


def plot_gold_correlations_by_minute(correlations):

    selected_features = [
        "xp_diff",
        "cs_diff",
        "kill_diff",
        "tower_diff",
        "dragon_diff",
        "baron_diff",
        "inhibitor_diff",
    ]

    plt.figure(figsize=(12, 6))

    for feature in selected_features:

        subset = correlations[
            correlations["feature"] == feature
        ].sort_values("minute")

        plt.plot(
            subset["minute"],
            subset["spearman_correlation"],
            label=FEATURE_LABELS[feature],
            linewidth=1.8,
        )

    for boundary in [15, 25]:

        plt.axvline(
            boundary,
            linestyle="--",
            color="gray",
            alpha=0.6,
        )

    plt.axhline(
        0,
        color="black",
        linewidth=0.8,
    )

    plt.ylim(-1, 1)

    plt.xlabel("Minuto de partida")

    plt.ylabel(
        "Correlación de Spearman con el oro"
    )

    plt.title(
        "Evolución temporal de las correlaciones "
        "con la diferencia de oro"
    )

    plt.legend(fontsize=9)

    plt.grid(alpha=0.2)

    save_figure(
        "gold_correlations_by_minute.png"
    )


# ============================================================
# EJECUCIÓN PRINCIPAL
# ============================================================

def main():

    train = load_training_data()

    print("=== ANÁLISIS DE CORRELACIONES ===")

    print("Método: Spearman")
    print("Partición: entrenamiento")
    print("Partidas:", train["match_id"].nunique())
    print("Observaciones:", len(train))
    print("Características:", len(FEATURES))

    matrices = calculate_correlations(train)

    comparison = compare_gold_correlations(
        matrices
    )

    minute_correlations = (
        calculate_minute_correlations(train)
    )

    high_correlations = identify_high_correlations(
        matrices["global"]
    )

    print("\n=== CORRELACIÓN CON ORO POR FASES ===")

    print(
        comparison.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n=== CORRELACIONES ELEVADAS (|rho| >= 0.80) ===")

    print(
        high_correlations.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n=== GENERACIÓN DE GRÁFICAS ===")

    # Matrices con las 21 características.
    for phase, matrix in matrices.items():

        plot_correlation_matrix(
            matrix,
            phase,
            FEATURES,
            "extended",
            annotate=False,
        )

    # Matrices más legibles para la memoria,
    # utilizando las 12 características originales.
    for phase, matrix in matrices.items():

        plot_correlation_matrix(
            matrix,
            phase,
            EXTENDED_FEATURES,
            "original",
            annotate=True,
        )

    plot_gold_correlations_by_phase(
        comparison
    )

    plot_gold_correlations_by_minute(
        minute_correlations
    )

    print("\n=== ANÁLISIS FINALIZADO ===")

    print("Resultados:", OUTPUT_DIR)
    print("Gráficas generadas: 10")
    print("Modelos reentrenados: 0")
    print("Datos utilizados: únicamente train")


if __name__ == "__main__":
    main()