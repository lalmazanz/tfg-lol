import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.special import expit

from train_logistic import (
    RESULTS_DIR,
    MODELS_DIR,
    match_weights,
)

from train_temporal_models import CONFIGURATIONS

from explain_models import (
    load_data,
    select_example_match,
)


# ============================================================
# CONFIGURACIÓN
# ============================================================

RANDOM_STATE = 42

BACKGROUND_SIZE = 30
SAMPLES_PER_PHASE = 100
N_PERMUTATIONS = 5

OUTPUT_DIR = RESULTS_DIR / "shap" / "hybrid"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

GOLD_FEATURES = CONFIGURATIONS["gold_temporal"]

EXTENDED_FEATURES = CONFIGURATIONS["extended_temporal"]

FEATURES = [
    feature for feature in EXTENDED_FEATURES
    if feature != "gold_diff_from_peak"
]

PHASES = {
    "early": (1, 14),
    "mid": (15, 24),
    "late": (25, np.inf),
}

PHASE_LABELS = {
    "early": "Early game",
    "mid": "Mid game",
    "late": "Late game",
}


# ============================================================
# CARGA DE MODELOS
# ============================================================

def load_models():

    names = {
        "early": "logistic_gold_temporal",
        "mid": "random_forest_extended_temporal",
        "late": "logistic_extended_temporal",
    }

    models = {
        phase: joblib.load(
            MODELS_DIR / f"{name}.joblib"
        )
        for phase, name in names.items()
    }

    # Evitar la creación repetida de grupos de hilos
    # durante las numerosas llamadas de SHAP.
    # No modifica el modelo almacenado en disco.
    models["mid"].set_params(n_jobs=1)

    return models


# ============================================================
# PREDICCIÓN NUMÉRICAMENTE CONTROLADA
# ============================================================

def logistic_predict_proba(model, X):

    scaler = model.named_steps["scaler"]
    estimator = model.named_steps["model"]

    if list(estimator.classes_) != [0, 1]:
        raise ValueError(
            "Orden inesperado de clases"
        )

    X_scaled = scaler.transform(X)

    coefficients = estimator.coef_[0]
    intercept = estimator.intercept_[0]

    if not np.isfinite(X_scaled).all():
        raise ValueError(
            "Características escaladas no finitas"
        )

    if not np.isfinite(coefficients).all():
        raise ValueError(
            "Coeficientes no finitos"
        )

    if not np.isfinite(intercept):
        raise ValueError(
            "Intercepto no finito"
        )

    # Cálculo equivalente a la decisión de la regresión,
    # evitando la multiplicación matricial de sklearn.
    scores = (
        np.sum(
            X_scaled * coefficients,
            axis=1,
        )
        + intercept
    )

    if not np.isfinite(scores).all():
        raise ValueError(
            "Log-odds no finitos"
        )

    probabilities = expit(scores)

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Probabilidades logísticas no finitas"
        )

    return probabilities


def create_predict_function(models):

    def predict(X):

        df = pd.DataFrame(
            np.asarray(X),
            columns=FEATURES,
        )

        # Reconstrucción de características derivadas.
        df["gold_time_interaction"] = (
            df["gold_diff"] * df["minute"]
        )

        df["gold_diff_from_peak"] = (
            df["gold_diff"]
            - df["gold_diff_max_so_far"]
        )

        minute = df["minute"].to_numpy()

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

        weights = {
            "early": 1 - transition_early_mid,

            "mid": (
                transition_early_mid
                * (1 - transition_mid_late)
            ),

            "late": transition_mid_late,
        }

        weights_sum = (
            weights["early"]
            + weights["mid"]
            + weights["late"]
        )

        if not np.allclose(weights_sum, 1):
            raise ValueError(
                "Los pesos no suman uno"
            )

        probabilities = np.zeros(len(df))

        feature_sets = {
            "early": GOLD_FEATURES,
            "mid": EXTENDED_FEATURES,
            "late": EXTENDED_FEATURES,
        }

        for phase, model in models.items():

            active = weights[phase] > 0

            if not active.any():
                continue

            X_phase = df.loc[
                active,
                feature_sets[phase],
            ]

            if phase in ["early", "late"]:

                phase_probabilities = (
                    logistic_predict_proba(
                        model,
                        X_phase,
                    )
                )

            else:

                positive_class = list(
                    model.classes_
                ).index(1)

                phase_probabilities = (
                    model.predict_proba(
                        X_phase
                    )[:, positive_class]
                )

            probabilities[active] += (
                weights[phase][active]
                * phase_probabilities
            )

        if not np.isfinite(probabilities).all():
            raise ValueError(
                "Predicciones híbridas no finitas"
            )

        if not (
            (probabilities >= -1e-12)
            & (probabilities <= 1 + 1e-12)
        ).all():

            raise ValueError(
                "Probabilidades híbridas inválidas"
            )

        return probabilities

    return predict


# ============================================================
# MUESTREO
# ============================================================

def select_samples(validation):

    samples = []

    global_weights = pd.Series(
        match_weights(validation),
        index=validation.index,
    )

    for phase, (start, end) in PHASES.items():

        subset = validation[
            (validation["minute"] >= start)
            & (validation["minute"] <= end)
        ].copy()

        if subset.empty:
            raise ValueError(
                f"Fase vacía: {phase}"
            )

        phase_weights = pd.Series(
            match_weights(subset),
            index=subset.index,
        )

        n = min(
            SAMPLES_PER_PHASE,
            len(subset),
        )

        sample = subset.sample(
            n=n,
            random_state=RANDOM_STATE,
        ).copy()

        sample["phase"] = phase

        # Corrección del muestreo estratificado.
        sample["global_weight"] = (
            global_weights.loc[sample.index]
            * len(subset) / n
        )

        sample["phase_weight"] = (
            phase_weights.loc[sample.index]
        )

        samples.append(sample)

        print(
            f"{phase}: "
            f"{sample['match_id'].nunique()} partidas, "
            f"{len(sample)} observaciones"
        )

    return pd.concat(
        samples,
        ignore_index=True,
    )


# ============================================================
# VALIDACIONES
# ============================================================

def verify_hybrid_predictions(
    predict,
    validation,
):

    saved = pd.read_csv(
        RESULTS_DIR /
        "hybrid_validation_predictions.csv"
    )

    keys = [
        "match_id",
        "minute",
        "blue_win",
    ]

    # Evitar duplicar minute.
    columns = list(
        dict.fromkeys(keys + FEATURES)
    )

    if saved.duplicated(keys).any():
        raise ValueError(
            "Predicciones guardadas duplicadas"
        )

    if validation.duplicated(keys).any():
        raise ValueError(
            "Observaciones de validación duplicadas"
        )

    expected_keys = (
        validation[keys]
        .sort_values(keys)
        .reset_index(drop=True)
    )

    saved_keys = (
        saved[keys]
        .sort_values(keys)
        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(
        expected_keys,
        saved_keys,
    )

    comparison = validation[
        columns
    ].merge(
        saved[
            keys + ["prob_hybrid_smooth"]
        ],
        on=keys,
        validate="one_to_one",
    )

    if len(comparison) != len(validation):
        raise ValueError(
            "Predicciones de validación incompletas"
        )

    calculated = predict(
        comparison[FEATURES]
    )

    expected = comparison[
        "prob_hybrid_smooth"
    ].to_numpy()

    error = np.max(
        np.abs(calculated - expected)
    )

    print(
        f"Error de reconstrucción del híbrido: "
        f"{error:.10f}"
    )

    if not np.allclose(
        calculated,
        expected,
        atol=1e-8,
        rtol=0,
    ):

        raise ValueError(
            "El híbrido no reproduce "
            "las predicciones guardadas"
        )

    return error


def verify_shap(
    explanation,
    probabilities,
):

    if not np.isfinite(explanation.values).all():
        raise ValueError(
            "Valores SHAP no finitos"
        )

    if not np.isfinite(explanation.base_values).all():
        raise ValueError(
            "Valores base no finitos"
        )

    reconstructed = (
        np.asarray(
            explanation.base_values
        ).reshape(-1)
        + explanation.values.sum(axis=1)
    )

    error = np.max(
        np.abs(
            reconstructed - probabilities
        )
    )

    print(
        f"Error de reconstrucción SHAP: "
        f"{error:.10f}"
    )

    if not np.allclose(
        reconstructed,
        probabilities,
        atol=1e-6,
        rtol=0,
    ):

        raise ValueError(
            "SHAP no reconstruye "
            "las probabilidades"
        )

    return error


# ============================================================
# CÁLCULO DE IMPORTANCIAS
# ============================================================

def calculate_importance(
    values,
    weights,
):

    importance = np.average(
        np.abs(values),
        axis=0,
        weights=weights,
    )

    total = importance.sum()

    return pd.DataFrame({
        "feature": FEATURES,

        "mean_abs_shap": importance,

        "relative_importance": (
            importance / total
            if total > 0
            else np.zeros_like(importance)
        ),

    }).sort_values(
        "mean_abs_shap",
        ascending=False,
    )


def calculate_phase_importance(
    explanation,
    sample,
):

    results = []

    for phase in PHASES:

        mask = (
            sample["phase"] == phase
        ).to_numpy()

        importance = calculate_importance(
            explanation.values[mask],
            sample.loc[mask, "phase_weight"],
        )

        importance["phase"] = phase

        importance["observations"] = mask.sum()

        importance["matches"] = (
            sample.loc[mask, "match_id"].nunique()
        )

        results.append(importance)

    return pd.concat(
        results,
        ignore_index=True,
    )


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


def plot_global(importance):

    data = importance.sort_values(
        "mean_abs_shap"
    )

    plt.figure(figsize=(10, 8))

    plt.barh(
        data["feature"],
        data["mean_abs_shap"] * 100,
    )

    plt.xlabel(
        "Media ponderada de |SHAP| "
        "(puntos porcentuales)"
    )

    plt.title(
        "Importancia global del modelo híbrido"
    )

    plt.grid(axis="x", alpha=0.2)

    save_figure(
        "hybrid_global_importance.png"
    )


def plot_beeswarm(
    explanation,
    importance,
):

    order = np.array([
        FEATURES.index(feature)
        for feature in importance["feature"]
    ])

    ax = shap.plots.beeswarm(
        explanation,
        max_display=len(FEATURES),
        order=order,
        show=False,
    )

    ax.set_xlabel(
        "Valor SHAP (probabilidad)"
    )

    ax.set_title(
        "Modelo híbrido suave"
    )

    save_figure(
        "hybrid_beeswarm.png"
    )


def plot_phases(
    phase_importance,
    global_importance,
):

    # Unión de las cinco características
    # principales de cada fase.
    selected = set()

    for phase in PHASES:

        top_features = phase_importance[
            phase_importance["phase"] == phase
        ].head(5)["feature"]

        selected.update(top_features)

    features = [
        feature
        for feature in global_importance["feature"]
        if feature in selected
    ]

    table = phase_importance.pivot(
        index="feature",
        columns="phase",
        values="relative_importance",
    )

    table = table.reindex(
        index=features[::-1],
        columns=["early", "mid", "late"],
    )

    table = table.rename(
        columns=PHASE_LABELS
    )

    ax = (table * 100).plot(
        kind="barh",
        figsize=(11, 8),
    )

    ax.set_xlabel(
        "Importancia relativa (%)"
    )

    ax.set_ylabel("Característica")

    ax.set_title(
        "Importancia por fases del modelo híbrido"
    )

    ax.legend(title="Fase")

    plt.grid(axis="x", alpha=0.2)

    save_figure(
        "hybrid_phase_importance.png"
    )


# ============================================================
# GUARDADO DE CONTRIBUCIONES
# ============================================================

def save_shap_values(
    sample,
    explanation,
    probabilities,
    filename,
):

    columns = [
        "match_id",
        "minute",
        "blue_win",
        "phase",
        "global_weight",
        "phase_weight",
    ]

    available_columns = [
        column for column in columns
        if column in sample.columns
    ]

    individual = sample[
        available_columns
    ].reset_index(drop=True).copy()

    individual["probability"] = probabilities

    individual["base_value"] = np.asarray(
        explanation.base_values
    ).reshape(-1)

    for i, feature in enumerate(FEATURES):

        individual[f"shap_{feature}"] = (
            explanation.values[:, i]
        )

    individual.to_csv(
        OUTPUT_DIR / filename,
        index=False,
    )


# ============================================================
# EXPLICACIONES INDIVIDUALES
# ============================================================

def explain_example(
    explainer,
    predict,
    validation,
    max_evals,
):

    match_id = select_example_match(
        validation
    )

    example = validation[
        (validation["match_id"] == match_id)
        & validation["minute"].isin([10, 20, 30])
    ].sort_values("minute")

    print("\nPartida individual:", match_id)

    explanation = explainer(
        example[FEATURES],
        max_evals=max_evals,
    )

    probabilities = predict(
        example[FEATURES]
    )

    verify_shap(
        explanation,
        probabilities,
    )

    save_shap_values(
        example,
        explanation,
        probabilities,
        "hybrid_example_shap_values.csv",
    )

    for i, (_, row) in enumerate(
        example.iterrows()
    ):

        minute = int(row["minute"])

        shap.plots.waterfall(
            explanation[i],
            max_display=12,
            show=False,
        )

        plt.title(
            f"Modelo híbrido - Minuto {minute}\n"
            f"P(victoria azul): "
            f"{probabilities[i]:.2%}"
        )

        save_figure(
            f"hybrid_waterfall_min{minute}.png"
        )

        print(
            f"Minuto {minute}: "
            f"{probabilities[i]:.2%}"
        )


# ============================================================
# EJECUCIÓN PRINCIPAL
# ============================================================

def main():

    print("=== SHAP DEL MODELO HÍBRIDO ===")

    train, validation = load_data()

    models = load_models()

    predict = create_predict_function(
        models
    )

    print("Versión SHAP:", shap.__version__)
    print("Características explicadas:", len(FEATURES))
    print("Partidas train:", train["match_id"].nunique())
    print("Partidas validation:", validation["match_id"].nunique())
    print("Conjunto de prueba: reservado")

    print("\n=== VALIDACIÓN DEL MODELO ===")

    prediction_error = verify_hybrid_predictions(
        predict,
        validation,
    )

    print("\n=== MUESTREO ===")

    sample = select_samples(validation)

    background = train[FEATURES].sample(
        n=min(BACKGROUND_SIZE, len(train)),
        weights=match_weights(train),
        random_state=RANDOM_STATE,
    )

    background.to_csv(
        OUTPUT_DIR / "hybrid_background.csv",
        index=False,
    )

    masker = shap.maskers.Independent(
        background,
        max_samples=BACKGROUND_SIZE,
    )

    explainer = shap.PermutationExplainer(
        predict,
        masker,
        feature_names=FEATURES,
        seed=RANDOM_STATE,
    )

    max_evals = (
        N_PERMUTATIONS
        * (2 * len(FEATURES) + 1)
    )

    print("\n=== CÁLCULO SHAP ===")

    print("Background:", len(background))
    print("Observaciones explicadas:", len(sample))
    print("Max evals:", max_evals)

    # Procesar por fases y guardar los resultados
    # progresivamente.
    phase_explanations = []

    for phase in PHASES:

        phase_sample = sample[
            sample["phase"] == phase
        ].copy()

        print(
            f"\nCalculando SHAP: {phase.upper()} "
            f"({len(phase_sample)} observaciones)",
            flush=True,
        )

        phase_explanation = explainer(
            phase_sample[FEATURES],
            max_evals=max_evals,
        )

        phase_probabilities = predict(
            phase_sample[FEATURES]
        )

        verify_shap(
            phase_explanation,
            phase_probabilities,
        )

        save_shap_values(
            phase_sample,
            phase_explanation,
            phase_probabilities,
            f"hybrid_shap_values_{phase}.csv",
        )

        phase_explanations.append(
            phase_explanation
        )

        print(
            f"Fase {phase.upper()} completada",
            flush=True,
        )

    # Reunir las explicaciones de las tres fases.
    explanation = shap.Explanation(
        values=np.concatenate([
            item.values
            for item in phase_explanations
        ], axis=0),

        base_values=np.concatenate([
            np.asarray(
                item.base_values
            ).reshape(-1)
            for item in phase_explanations
        ]),

        data=sample[FEATURES].to_numpy(),

        feature_names=FEATURES,
    )

    probabilities = predict(
        sample[FEATURES]
    )

    print("\n=== VALIDACIÓN GLOBAL SHAP ===")

    error = verify_shap(
        explanation,
        probabilities,
    )

    save_shap_values(
        sample,
        explanation,
        probabilities,
        "hybrid_shap_values.csv",
    )

    # Importancia global.
    global_importance = calculate_importance(
        explanation.values,
        sample["global_weight"],
    )

    # Importancia por fases.
    phase_importance = calculate_phase_importance(
        explanation,
        sample,
    )

    global_importance.to_csv(
        OUTPUT_DIR /
        "hybrid_global_importance.csv",
        index=False,
    )

    phase_importance.to_csv(
        OUTPUT_DIR /
        "hybrid_phase_importance.csv",
        index=False,
    )

    # Metadatos de reproducibilidad.
    pd.DataFrame([{
        "shap_version": shap.__version__,
        "background_size": len(background),
        "sample_size": len(sample),
        "samples_per_phase": SAMPLES_PER_PHASE,
        "n_features": len(FEATURES),
        "permutation_budget": N_PERMUTATIONS,
        "max_evals": max_evals,
        "max_prediction_error": prediction_error,
        "max_reconstruction_error": error,
        "random_state": RANDOM_STATE,
        "rf_n_jobs": 1,
        "scale": "probability",
    }]).to_csv(
        OUTPUT_DIR / "hybrid_shap_metadata.csv",
        index=False,
    )

    # Generación de gráficas.
    print("\n=== GENERACIÓN DE GRÁFICAS ===")

    plot_global(global_importance)

    plot_beeswarm(
        explanation,
        global_importance,
    )

    plot_phases(
        phase_importance,
        global_importance,
    )

    # Resultados globales.
    print("\n=== IMPORTANCIA GLOBAL ===")

    print(
        global_importance.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    # Resultados por fases.
    print("\n=== IMPORTANCIA POR FASES ===")

    for phase in PHASES:

        print(f"\n{phase.upper()}")

        print(
            phase_importance[
                phase_importance["phase"] == phase
            ].head(5)[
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

    # Explicaciones de una partida concreta.
    print("\n=== EXPLICACIONES INDIVIDUALES ===")

    explain_example(
        explainer,
        predict,
        validation,
        max_evals,
    )

    print("\n=== EXPLICABILIDAD FINALIZADA ===")

    print("Observaciones explicadas:", len(sample))
    print("Características explicadas:", len(FEATURES))
    print("Resultados:", OUTPUT_DIR)
    print("Conjunto de prueba: reservado")


if __name__ == "__main__":
    main()