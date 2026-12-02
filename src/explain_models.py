import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.special import expit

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


RANDOM_STATE = 42

BACKGROUND_SIZE = 100
BEESWARM_SIZE = 2000
MIN_MATCHES_PLOT = 30

SHAP_DIR = RESULTS_DIR / "shap"
SHAP_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "logistic_gold_temporal": {
        "type": "linear",
        "features": CONFIGURATIONS["gold_temporal"],
        "scale": "log_odds",
    },

    "random_forest_extended_temporal": {
        "type": "tree",
        "features": CONFIGURATIONS["extended_temporal"],
        "scale": "probability",
    },

    "logistic_extended_temporal": {
        "type": "linear",
        "features": CONFIGURATIONS["extended_temporal"],
        "scale": "log_odds",
    },
}

PHASES = {
    "early": (1, 14),
    "mid": (15, 24),
    "late": (25, np.inf),
}

FEATURE_GROUPS = {
    "economic_state": [
        "gold_diff",
        "gold_diff_pct",
    ],

    "economic_history": [
        "gold_diff_change_3m",
        "gold_diff_change_5m",
        "gold_diff_max_so_far",
        "gold_diff_min_so_far",
        "gold_diff_from_peak",
    ],

    "experience": [
        "xp_diff",
        "xp_diff_change_5m",
    ],

    "farming": [
        "cs_diff",
    ],

    "combat": [
        "kill_diff",
        "kill_diff_change_5m",
    ],

    "strategic_objectives": [
        "tower_diff",
        "dragon_diff",
        "herald_diff",
        "baron_diff",
        "horde_diff",
        "inhibitor_diff",
        "tower_diff_change_5m",
        "dragon_diff_change_5m",
    ],

    "time": [
        "minute",
    ],

    "gold_time_interaction": [
        "gold_time_interaction",
    ],
}


def load_data():

    df = pd.read_csv(DATASET)
    splits = pd.read_csv(SPLITS)

    df["gold_time_interaction"] = (
        df["gold_diff"] * df["minute"]
    )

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
    ].reset_index(drop=True)

    validation = df[
        df["split"] == "validation"
    ].reset_index(drop=True)

    if train.empty or validation.empty:
        raise ValueError("Particiones vacías")

    if set(train["match_id"]) & set(validation["match_id"]):
        raise ValueError("Fuga de información")

    return train, validation


def calculate_shap(
    model,
    model_type,
    features,
    train,
    validation,
):

    X_train = train[features]
    X_val = validation[features]

    if not np.isfinite(X_train.to_numpy()).all():
        raise ValueError("Características train no finitas")

    if not np.isfinite(X_val.to_numpy()).all():
        raise ValueError("Características validation no finitas")

    if model_type == "linear":

        scaler = model.named_steps["scaler"]
        estimator = model.named_steps["model"]

        # Background extraído exclusivamente de train.
        # Ponderación para equilibrar las partidas.
        background = X_train.sample(
            n=min(BACKGROUND_SIZE, len(X_train)),
            weights=match_weights(train),
            random_state=RANDOM_STATE,
        )

        background_scaled = scaler.transform(
            background
        )

        X_scaled = scaler.transform(X_val)

        masker = shap.maskers.Independent(
            background_scaled,
            max_samples=BACKGROUND_SIZE,
        )

        explainer = shap.LinearExplainer(
            estimator,
            masker,
        )

        explanation = explainer(X_scaled)

        values = np.asarray(explanation.values)

        base_values = np.asarray(
            explanation.base_values
        ).reshape(-1)

        # Reconstrucción de las probabilidades
        # a partir de las contribuciones en log-odds.
        reconstructed = expit(
            base_values + values.sum(axis=1)
        )

    elif model_type == "tree":

        # Utiliza la distribución registrada
        # en las rutas de los árboles durante train.
        explainer = shap.TreeExplainer(
            model,
            feature_perturbation="tree_path_dependent",
            model_output="raw",
        )

        explanation = explainer(
            X_val,
            check_additivity=True,
        )

        positive_class = list(model.classes_).index(1)

        # Seleccionar la clase positiva: victoria azul.
        values = np.asarray(
            explanation.values
        )[:, :, positive_class]

        base_values = np.asarray(
            explanation.base_values
        )[:, positive_class]

        reconstructed = (
            base_values + values.sum(axis=1)
        )

    else:

        raise ValueError(
            f"Tipo de modelo desconocido: {model_type}"
        )

    positive_class = list(model.classes_).index(1)

    probabilities = model.predict_proba(
        X_val
    )[:, positive_class]

    if not np.isfinite(values).all():
        raise ValueError("Valores SHAP no finitos")

    if not np.isfinite(base_values).all():
        raise ValueError("Valores base no finitos")

    if not np.isfinite(probabilities).all():
        raise ValueError("Probabilidades no finitas")

    max_error = np.max(
        np.abs(probabilities - reconstructed)
    )

    print(
        f"Error máximo de reconstrucción: "
        f"{max_error:.10f}"
    )

    if not np.allclose(
        probabilities,
        reconstructed,
        atol=1e-6,
        rtol=0,
    ):

        raise ValueError(
            "SHAP no reconstruye correctamente "
            "las predicciones"
        )

    # Recuperamos los valores originales para
    # facilitar la interpretación de las gráficas.
    explanation = shap.Explanation(
        values=values,
        base_values=base_values,
        data=X_val.to_numpy(),
        feature_names=features,
    )

    return explanation, probabilities, max_error


def calculate_importance(
    explanation,
    subset,
    features,
):

    weights = match_weights(subset)

    importance = np.average(
        np.abs(explanation.values),
        axis=0,
        weights=weights,
    )

    total = importance.sum()

    relative = (
        importance / total
        if total > 0
        else np.zeros_like(importance)
    )

    return pd.DataFrame({
        "feature": features,
        "mean_abs_shap": importance,
        "relative_importance": relative,
    }).sort_values(
        "mean_abs_shap",
        ascending=False,
    )


def calculate_phase_importance(
    explanation,
    validation,
    features,
):

    results = []

    for phase, (start, end) in PHASES.items():

        mask = (
            (validation["minute"] >= start)
            & (validation["minute"] <= end)
        ).to_numpy()

        if not mask.any():
            continue

        subset = validation.loc[mask]

        importance = calculate_importance(
            explanation[mask],
            subset,
            features,
        )

        importance["phase"] = phase
        importance["matches"] = subset["match_id"].nunique()
        importance["observations"] = len(subset)

        results.append(importance)

    return pd.concat(
        results,
        ignore_index=True,
    )


def calculate_minute_importance(
    explanation,
    validation,
    features,
):

    results = []

    for minute in sorted(
        validation["minute"].unique()
    ):

        mask = (
            validation["minute"] == minute
        ).to_numpy()

        subset = validation.loc[mask]

        importance = calculate_importance(
            explanation[mask],
            subset,
            features,
        )

        importance["minute"] = minute
        importance["matches"] = subset["match_id"].nunique()

        results.append(importance)

    return pd.concat(
        results,
        ignore_index=True,
    )


def calculate_group_importance(
    explanation,
    validation,
    features,
):

    weights = match_weights(validation)

    results = []

    for group, group_features in FEATURE_GROUPS.items():

        indices = [
            features.index(feature)
            for feature in group_features
            if feature in features
        ]

        if not indices:
            continue

        # Magnitud de la contribución neta del grupo.
        group_values = explanation.values[
            :, indices
        ].sum(axis=1)

        importance = np.average(
            np.abs(group_values),
            weights=weights,
        )

        results.append({
            "group": group,
            "n_features": len(indices),
            "mean_abs_group_shap": importance,
        })

    result = pd.DataFrame(results)

    total = result["mean_abs_group_shap"].sum()

    result["relative_importance"] = (
        result["mean_abs_group_shap"] / total
        if total > 0
        else 0.0
    )

    return result.sort_values(
        "mean_abs_group_shap",
        ascending=False,
    )


def plot_global_importance(
    importance,
    model_name,
    scale,
):

    data = importance.sort_values(
        "mean_abs_shap",
        ascending=True,
    )

    plt.figure(figsize=(10, 8))

    plt.barh(
        data["feature"],
        data["mean_abs_shap"],
    )

    plt.xlabel(f"Media ponderada de |SHAP| ({scale})")
    plt.title(f"Importancia global - {model_name}")

    plt.grid(axis="x", alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        SHAP_DIR / f"{model_name}_importance.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def plot_beeswarm(
    explanation,
    validation,
    importance,
    model_name,
    scale,
):

    sample = validation.sample(
        n=min(BEESWARM_SIZE, len(validation)),
        weights=match_weights(validation),
        random_state=RANDOM_STATE,
    )

    order = [
        explanation.feature_names.index(feature)
        for feature in importance["feature"]
    ]

    ax = shap.plots.beeswarm(
        explanation[sample.index.to_numpy()],
        max_display=len(explanation.feature_names),
        order=np.asarray(order),
        show=False,
    )

    ax.set_xlabel(f"Valor SHAP ({scale})")
    ax.set_title(model_name)

    plt.tight_layout()

    plt.savefig(
        SHAP_DIR / f"{model_name}_beeswarm.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def plot_phase_importance(
    phase_importance,
    global_importance,
    model_name,
):

    features = global_importance[
        "feature"
    ].head(10).tolist()

    table = phase_importance.pivot(
        index="feature",
        columns="phase",
        values="relative_importance",
    )

    table = table.reindex(
        index=features,
        columns=["early", "mid", "late"],
    )

    table = table.iloc[::-1]

    ax = table.plot(
        kind="barh",
        figsize=(11, 8),
    )

    ax.set_xlabel("Importancia relativa")
    ax.set_ylabel("Característica")
    ax.set_title(f"Importancia por fases - {model_name}")

    plt.grid(axis="x", alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        SHAP_DIR / f"{model_name}_phases.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def plot_minute_importance(
    minute_importance,
    global_importance,
    model_name,
):

    features = global_importance[
        "feature"
    ].head(6).tolist()

    plt.figure(figsize=(11, 6))

    for feature in features:

        subset = minute_importance[
            (minute_importance["feature"] == feature)
            & (
                minute_importance["matches"]
                >= MIN_MATCHES_PLOT
            )
        ].sort_values("minute")

        plt.plot(
            subset["minute"],
            subset["relative_importance"],
            label=feature,
            linewidth=1.8,
        )

    for boundary in [15, 25]:

        plt.axvline(
            boundary,
            linestyle="--",
            color="gray",
            alpha=0.5,
        )

    plt.xlabel("Minuto de partida")
    plt.ylabel("Importancia relativa")
    plt.title(f"Evolución temporal - {model_name}")

    plt.legend(fontsize=8)
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        SHAP_DIR / f"{model_name}_minutes.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def select_example_match(validation):

    # Seleccionar de forma reproducible una partida
    # con observaciones hasta el minuto 30.
    durations = validation.groupby(
        "match_id"
    )["minute"].max()

    eligible = durations[
        durations >= 30
    ].index.to_series()

    if eligible.empty:
        raise ValueError("No hay partidas elegibles")

    return eligible.sample(
        n=1,
        random_state=RANDOM_STATE,
    ).iloc[0]


def plot_individual_explanations(
    explanation,
    validation,
    probabilities,
    model_name,
    scale,
    example_match,
):

    for minute in [10, 20, 30]:

        mask = (
            (validation["match_id"] == example_match)
            & (validation["minute"] == minute)
        )

        indices = validation.index[mask]

        if len(indices) != 1:
            continue

        index = indices[0]

        shap.plots.waterfall(
            explanation[index],
            max_display=12,
            show=False,
        )

        plt.title(
            f"{model_name}\n"
            f"Minuto {minute} | "
            f"P(victoria azul): "
            f"{probabilities[index]:.2%}\n"
            f"Escala: {scale}"
        )

        plt.tight_layout()

        plt.savefig(
            SHAP_DIR /
            f"{model_name}_waterfall_min{minute}.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()


def main():

    train, validation = load_data()

    print("=== EXPLICABILIDAD SHAP ===")

    print("Versión SHAP:", shap.__version__)
    print("Partidas train:", train["match_id"].nunique())
    print("Partidas validation:", validation["match_id"].nunique())
    print("Observaciones validation:", len(validation))
    print("Conjunto de prueba: reservado")

    example_match = select_example_match(
        validation
    )

    print("Partida de ejemplo:", example_match)

    all_global = []
    all_phases = []
    all_minutes = []
    all_groups = []
    reconstruction_checks = []

    for model_name, config in MODELS.items():

        print(f"\n=== {model_name.upper()} ===", flush=True)

        features = config["features"]
        scale = config["scale"]

        model = joblib.load(
            MODELS_DIR / f"{model_name}.joblib"
        )

        print("Características:", len(features))
        print("Escala:", scale)
        print("Calculando SHAP...", flush=True)

        explanation, probabilities, max_error = calculate_shap(
            model,
            config["type"],
            features,
            train,
            validation,
        )

        print("Dimensiones SHAP:", explanation.values.shape)

        global_importance = calculate_importance(
            explanation,
            validation,
            features,
        )

        phase_importance = calculate_phase_importance(
            explanation,
            validation,
            features,
        )

        minute_importance = calculate_minute_importance(
            explanation,
            validation,
            features,
        )

        group_importance = calculate_group_importance(
            explanation,
            validation,
            features,
        )

        # Guardado de contribuciones individuales.
        individual = validation[
            ["match_id", "minute", "blue_win"]
        ].copy()

        individual["probability"] = probabilities
        individual["base_value"] = explanation.base_values
        individual["scale"] = scale

        for i, feature in enumerate(features):

            individual[f"shap_{feature}"] = (
                explanation.values[:, i]
            )

        individual.to_csv(
            SHAP_DIR / f"{model_name}_shap_values.csv",
            index=False,
        )

        # Gráficas.
        plot_global_importance(
            global_importance,
            model_name,
            scale,
        )

        plot_beeswarm(
            explanation,
            validation,
            global_importance,
            model_name,
            scale,
        )

        plot_phase_importance(
            phase_importance,
            global_importance,
            model_name,
        )

        plot_minute_importance(
            minute_importance,
            global_importance,
            model_name,
        )

        plot_individual_explanations(
            explanation,
            validation,
            probabilities,
            model_name,
            scale,
            example_match,
        )

        print("\n=== IMPORTANCIA GLOBAL ===")

        print(
            global_importance.to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}",
            )
        )

        print("\n=== IMPORTANCIA POR FASES ===")

        for phase in PHASES:

            print(f"\n{phase.upper()}")

            subset = phase_importance[
                phase_importance["phase"] == phase
            ]

            print(
                subset.head(5)[
                    [
                        "feature",
                        "mean_abs_shap",
                        "relative_importance",
                    ]
                ].to_string(
                    index=False,
                    float_format=lambda x: f"{x:.6f}",
                )
            )

        print("\n=== IMPORTANCIA AGRUPADA ===")

        print(
            group_importance.to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}",
            )
        )

        for table in [
            global_importance,
            phase_importance,
            minute_importance,
            group_importance,
        ]:

            table["model"] = model_name
            table["scale"] = scale

        all_global.append(global_importance)
        all_phases.append(phase_importance)
        all_minutes.append(minute_importance)
        all_groups.append(group_importance)

        reconstruction_checks.append({
            "model": model_name,
            "scale": scale,
            "max_reconstruction_error": max_error,
        })

        # Guardado progresivo.
        outputs = {
            "shap_global_importance.csv": all_global,
            "shap_phase_importance.csv": all_phases,
            "shap_minute_importance.csv": all_minutes,
            "shap_group_importance.csv": all_groups,
        }

        for filename, tables in outputs.items():

            pd.concat(
                tables,
                ignore_index=True,
            ).to_csv(
                SHAP_DIR / filename,
                index=False,
            )

        pd.DataFrame(
            reconstruction_checks
        ).to_csv(
            SHAP_DIR / "shap_reconstruction_checks.csv",
            index=False,
        )

    print("\n=== ANÁLISIS SHAP FINALIZADO ===")

    print("Modelos explicados:", len(MODELS))
    print("Observaciones por modelo:", len(validation))
    print("Partida de ejemplo:", example_match)
    print("Resultados:", SHAP_DIR)
    print("Conjunto de prueba: reservado")


if __name__ == "__main__":
    main()