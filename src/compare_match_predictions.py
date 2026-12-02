import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from train_logistic import RESULTS_DIR


# ============================================================
# CONFIGURACIÓN
# ============================================================

RANDOM_STATE = 42

TEST_DIR = RESULTS_DIR / "test"

OUTPUT_DIR = TEST_DIR / "match_examples"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

KEYS = ["match_id", "minute", "blue_win"]

MIN_DURATION = 25

MODELS = {
    "logistic_gold_only": {
        "label": "Logística - Oro",
        "color": "#808080",
        "linestyle": "--",
    },

    "logistic_gold_temporal": {
        "label": "Logística - Oro temporal",
        "color": "#D97706",
        "linestyle": "--",
    },

    "random_forest_extended_temporal": {
        "label": "Random Forest - Temporal",
        "color": "#16836D",
        "linestyle": "-",
    },

    "logistic_extended_temporal": {
        "label": "Logística - Ampliada temporal",
        "color": "#0077B6",
        "linestyle": "-",
    },

    "hybrid_smooth": {
        "label": "Híbrido suave",
        "color": "#9465B5",
        "linestyle": "-",
    },
}

CASE_LABELS = {
    "dominant": "Partida con dominio claro",
    "balanced": "Partida igualada",
    "comeback": "Partida con remontada",
    "disagreement": "Discrepancia entre modelos",
}


# ============================================================
# CARGA DE DATOS
# ============================================================

def load_data():

    predictions = pd.read_csv(
        TEST_DIR / "test_predictions.csv"
    )

    dataset = pd.read_csv(
        TEST_DIR / "test_dataset.csv"
    )

    if predictions.duplicated(
        ["match_id", "minute"]
    ).any():
        raise ValueError("Predicciones duplicadas")

    if dataset.duplicated(
        ["match_id", "minute"]
    ).any():
        raise ValueError("Observaciones duplicadas")

    df = dataset.merge(
        predictions,
        on=KEYS,
        validate="one_to_one",
    )

    if len(df) != 11995:
        raise ValueError(
            "Número inesperado de observaciones"
        )

    if df["match_id"].nunique() != 447:
        raise ValueError(
            "Número inesperado de partidas"
        )

    if not df.groupby("match_id")[
        "blue_win"
    ].nunique().eq(1).all():
        raise ValueError(
            "Etiquetas inconsistentes por partida"
        )

    for model in MODELS:

        if not np.isfinite(df[model]).all():
            raise ValueError(
                f"Predicciones no finitas: {model}"
            )

        if not df[model].between(0, 1).all():
            raise ValueError(
                f"Probabilidades inválidas: {model}"
            )

    return df.sort_values(
        ["match_id", "minute"]
    ).reset_index(drop=True)


# ============================================================
# CARACTERIZACIÓN DE PARTIDAS
# ============================================================

def calculate_match_profiles(df):

    results = []

    for match_id, match in df.groupby("match_id"):

        match = match.sort_values("minute")

        winner = int(match["blue_win"].iloc[0])

        # Diferencia económica desde la perspectiva
        # del equipo que finalmente gana.
        winner_gold = (
            match["gold_diff"].to_numpy()
            if winner == 1
            else -match["gold_diff"].to_numpy()
        )

        after_minute_15 = (
            match["minute"].to_numpy() >= 15
        )

        minimum_gold_after_15 = (
            winner_gold[after_minute_15].min()
            if after_minute_15.any()
            else np.nan
        )

        disagreement = np.abs(
            match["logistic_gold_only"]
            - match["logistic_extended_temporal"]
        )

        results.append({
            "match_id": match_id,

            "blue_win": winner,

            "last_minute": match["minute"].max(),

            "observations": len(match),

            "winner_gold_final": winner_gold[-1],

            "winner_gold_min": winner_gold.min(),

            "winner_gold_min_after_15":
                minimum_gold_after_15,

            "winner_gold_leading_fraction":
                np.mean(winner_gold > 0),

            "mean_absolute_relative_gold":
                match["gold_diff_pct"].abs().mean(),

            "mean_disagreement":
                disagreement.mean(),

            "max_disagreement":
                disagreement.max(),
        })

    return pd.DataFrame(results)


# ============================================================
# SELECCIÓN DE EJEMPLOS
# ============================================================

def select_matches(profiles):

    eligible = profiles[
        profiles["last_minute"] >= MIN_DURATION
    ].copy()

    selected = {}

    used_matches = set()

    def select_case(case, candidates, sort_column, ascending):

        candidates = candidates[
            ~candidates["match_id"].isin(used_matches)
        ]

        if candidates.empty:
            raise ValueError(
                f"No hay partidas para el caso {case}"
            )

        row = candidates.sort_values(
            [sort_column, "match_id"],
            ascending=[ascending, True],
        ).iloc[0]

        selected[case] = row["match_id"]

        used_matches.add(row["match_id"])

    # 1. Dominio claro.
    dominant = eligible[
        (
            eligible["winner_gold_leading_fraction"]
            >= 0.90
        )
        & (
            eligible["winner_gold_final"]
            >= 5000
        )
    ]

    select_case(
        "dominant",
        dominant,
        "winner_gold_leading_fraction",
        False,
    )

    # 2. Partida igualada.
    select_case(
        "balanced",
        eligible,
        "mean_absolute_relative_gold",
        True,
    )

    # 3. Remontada.
    comeback = eligible[
        eligible["winner_gold_min_after_15"]
        <= -3000
    ]

    select_case(
        "comeback",
        comeback,
        "winner_gold_min_after_15",
        True,
    )

    # 4. Discrepancia entre modelos.
    select_case(
        "disagreement",
        eligible,
        "mean_disagreement",
        False,
    )

    return selected


# ============================================================
# MÉTRICAS INDIVIDUALES
# ============================================================

def calculate_match_metrics(match, case):

    results = []

    y = match["blue_win"].to_numpy()

    epsilon = np.finfo(float).eps

    for model in MODELS:

        probabilities = match[model].to_numpy()

        predicted = (
            probabilities >= 0.5
        ).astype(int)

        clipped = np.clip(
            probabilities,
            epsilon,
            1 - epsilon,
        )

        results.append({
            "case": case,

            "match_id": match["match_id"].iloc[0],

            "model": model,

            "accuracy":
                np.mean(predicted == y),

            "brier":
                np.mean((probabilities - y) ** 2),

            "log_loss":
                np.mean(
                    -(
                        y * np.log(clipped)
                        + (1 - y) * np.log(1 - clipped)
                    )
                ),

            "initial_probability":
                probabilities[0],

            "final_probability":
                probabilities[-1],
        })

    return pd.DataFrame(results)


# ============================================================
# VISUALIZACIONES
# ============================================================

def plot_match(match, case):

    match = match.sort_values("minute")

    match_id = match["match_id"].iloc[0]

    winner = (
        "Equipo azul"
        if match["blue_win"].iloc[0] == 1
        else "Equipo rojo"
    )

    minute = match["minute"].to_numpy()

    gold = match["gold_diff"].to_numpy()

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(12, 9),
        sharex=True,
        gridspec_kw={
            "height_ratios": [2, 1],
        },
    )

    ax_prob, ax_gold = axes

    # Probabilidades de victoria.
    for model, config in MODELS.items():

        ax_prob.plot(
            minute,
            match[model] * 100,
            label=config["label"],
            color=config["color"],
            linestyle=config["linestyle"],
            linewidth=2.2,
        )

    ax_prob.axhline(
        50,
        color="black",
        linestyle=":",
        alpha=0.6,
    )

    ax_prob.set_ylabel(
        "Probabilidad de victoria azul (%)"
    )

    ax_prob.set_ylim(0, 100)

    ax_prob.legend(
        loc="best",
        fontsize=8,
    )

    ax_prob.grid(alpha=0.2)

    ax_prob.set_title(
        f"{CASE_LABELS[case]}\n"
        f"{match_id} | Ganador: {winner}"
    )

    # Evolución de la diferencia económica.
    ax_gold.plot(
        minute,
        gold,
        color="black",
        linewidth=1.6,
    )

    ax_gold.fill_between(
        minute,
        gold,
        0,
        where=gold >= 0,
        color="#0077B6",
        alpha=0.25,
        interpolate=True,
        label="Ventaja azul",
    )

    ax_gold.fill_between(
        minute,
        gold,
        0,
        where=gold < 0,
        color="#D1495B",
        alpha=0.25,
        interpolate=True,
        label="Ventaja roja",
    )

    ax_gold.axhline(
        0,
        color="black",
        linestyle=":",
        alpha=0.6,
    )

    ax_gold.set_xlabel("Minuto de partida")

    ax_gold.set_ylabel(
        "Diferencia de oro"
    )

    ax_gold.legend(
        fontsize=8
    )

    ax_gold.grid(alpha=0.2)

    # Límites de las fases.
    for ax in axes:

        for boundary in [15, 25]:

            ax.axvline(
                boundary,
                color="gray",
                linestyle=":",
                alpha=0.6,
            )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"match_{case}.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_disagreement_details(match):

    match = match.sort_values("minute")

    difference = (
        match["logistic_extended_temporal"]
        - match["logistic_gold_only"]
    ) * 100

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(12, 10),
        sharex=True,
    )

    # Diferencia de predicciones.
    axes[0].plot(
        match["minute"],
        difference,
        color="#0077B6",
        linewidth=2,
    )

    axes[0].axhline(
        0,
        color="black",
        linestyle="--",
        alpha=0.5,
    )

    axes[0].set_ylabel(
        "Diferencia de probabilidad (pp)"
    )

    axes[0].set_title(
        "Discrepancia: modelo multivariable "
        "frente a Gold Only"
    )

    # Experiencia.
    axes[1].plot(
        match["minute"],
        match["xp_diff"],
        color="#16836D",
        linewidth=2,
    )

    axes[1].axhline(
        0,
        color="black",
        linestyle=":",
    )

    axes[1].set_ylabel(
        "Diferencia de experiencia"
    )

    # Dragones y eliminaciones.
    axes[2].step(
        match["minute"],
        match["dragon_diff"],
        where="post",
        label="Dragones",
        linewidth=2,
    )

    axes[2].step(
        match["minute"],
        match["kill_diff"],
        where="post",
        label="Eliminaciones",
        linewidth=2,
    )

    axes[2].axhline(
        0,
        color="black",
        linestyle=":",
    )

    axes[2].set_xlabel(
        "Minuto de partida"
    )

    axes[2].set_ylabel(
        "Diferencia entre equipos"
    )

    axes[2].legend()

    for ax in axes:

        ax.grid(alpha=0.2)

        for boundary in [15, 25]:

            ax.axvline(
                boundary,
                color="gray",
                linestyle=":",
                alpha=0.5,
            )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR /
        "match_disagreement_details.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# EJECUCIÓN PRINCIPAL
# ============================================================

def main():

    df = load_data()

    print("=== COMPARACIÓN DE PARTIDAS REALES ===")

    print("Partidas:", df["match_id"].nunique())
    print("Observaciones:", len(df))

    profiles = calculate_match_profiles(df)

    profiles.to_csv(
        OUTPUT_DIR / "match_profiles.csv",
        index=False,
    )

    selected = select_matches(profiles)

    all_metrics = []

    selected_profiles = []

    for case, match_id in selected.items():

        print(f"\n=== {case.upper()} ===")

        match = df[
            df["match_id"] == match_id
        ].copy()

        profile = profiles[
            profiles["match_id"] == match_id
        ].copy()

        profile["case"] = case

        selected_profiles.append(profile)

        print(
            profile.to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}",
            )
        )

        metrics = calculate_match_metrics(
            match,
            case,
        )

        all_metrics.append(metrics)

        print("\nMétricas individuales:")

        print(
            metrics.sort_values("log_loss")[
                [
                    "model",
                    "accuracy",
                    "brier",
                    "log_loss",
                    "final_probability",
                ]
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}",
            )
        )

        plot_match(
            match,
            case,
        )

        match.to_csv(
            OUTPUT_DIR / f"match_{case}.csv",
            index=False,
        )

        if case == "disagreement":

            plot_disagreement_details(
                match
            )

    pd.concat(
        selected_profiles,
        ignore_index=True,
    ).to_csv(
        OUTPUT_DIR / "selected_matches.csv",
        index=False,
    )

    pd.concat(
        all_metrics,
        ignore_index=True,
    ).to_csv(
        OUTPUT_DIR / "selected_match_metrics.csv",
        index=False,
    )

    print("\n=== COMPARACIÓN FINALIZADA ===")

    print("Partidas seleccionadas:", len(selected))
    print("Gráficas generadas: 5")
    print("Resultados:", OUTPUT_DIR)
    print("Modelos reentrenados: 0")


if __name__ == "__main__":
    main()