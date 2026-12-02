from pathlib import Path

import numpy as np
import pandas as pd


INPUT_PATH = Path(
    "data/processed/dataset_16_20.csv"
)

OUTPUT_PATH = Path(
    "data/processed/dataset_16_20_temporal.csv"
)


TEMPORAL_FEATURES = [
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


def add_temporal_features(df):

    df = df.sort_values(
        ["match_id", "minute"]
    ).reset_index(drop=True).copy()

    if df.duplicated(["match_id", "minute"]).any():
        raise ValueError("Observaciones duplicadas")

    grouped = df.groupby("match_id", sort=False)

    # Comprobar continuidad temporal.
    minute_diff = grouped["minute"].diff().dropna()

    if not minute_diff.eq(1).all():
        raise ValueError("Existen saltos entre minutos")

    if not grouped["minute"].min().eq(1).all():
        raise ValueError("Hay partidas que no comienzan en minuto 1")

    # Cambios recientes de las variables.
    changes = [
        ("gold_diff", 3),
        ("gold_diff", 5),
        ("xp_diff", 5),
        ("kill_diff", 5),
        ("tower_diff", 5),
        ("dragon_diff", 5),
    ]

    for feature, window in changes:

        previous = grouped[feature].shift(window)

        # Si todavía no hay suficientes minutos,
        # utilizar el primer instante disponible.
        first_value = grouped[feature].transform("first")

        previous = previous.fillna(first_value)

        df[f"{feature}_change_{window}m"] = (
            df[feature] - previous
        )

    # Máxima ventaja económica alcanzada.
    df["gold_diff_max_so_far"] = (
        grouped["gold_diff"].cummax()
    )

    # Mayor desventaja económica alcanzada.
    df["gold_diff_min_so_far"] = (
        grouped["gold_diff"].cummin()
    )

    # Diferencia respecto al máximo histórico.
    df["gold_diff_from_peak"] = (
        df["gold_diff"]
        - df["gold_diff_max_so_far"]
    )

    return df


def validate_features(original, enriched):

    if len(original) != len(enriched):
        raise ValueError("Ha cambiado el número de observaciones")

    if original["match_id"].nunique() != enriched["match_id"].nunique():
        raise ValueError("Ha cambiado el número de partidas")

    original_sorted = original.sort_values(
        ["match_id", "minute"]
    ).reset_index(drop=True)

    # Comprobar que las columnas originales
    # no han sido modificadas.
    pd.testing.assert_frame_equal(
        original_sorted,
        enriched[original.columns],
    )

    if enriched[TEMPORAL_FEATURES].isna().any().any():
        raise ValueError("Valores nulos en nuevas variables")

    if not np.isfinite(
        enriched[TEMPORAL_FEATURES].to_numpy(dtype=float)
    ).all():
        raise ValueError("Valores no finitos")

    if not (
        enriched["gold_diff_max_so_far"]
        >= enriched["gold_diff"]
    ).all():
        raise ValueError("Máximo histórico incorrecto")

    if not (
        enriched["gold_diff_min_so_far"]
        <= enriched["gold_diff"]
    ).all():
        raise ValueError("Mínimo histórico incorrecto")

    if not enriched["gold_diff_from_peak"].le(0).all():
        raise ValueError("Diferencia respecto al máximo incorrecta")

    first_rows = enriched.groupby("match_id").head(1)

    change_columns = [
        feature for feature in TEMPORAL_FEATURES
        if "_change_" in feature
    ]

    if not first_rows[change_columns].eq(0).all().all():
        raise ValueError("Cambios incorrectos en primer minuto")

    # Comprobar que las características no dependen
    # de observaciones futuras.
    sample_ids = (
        enriched["match_id"]
        .drop_duplicates()
        .sample(n=50, random_state=42)
    )

    for match_id in sample_ids:

        match = original[
            original["match_id"] == match_id
        ].sort_values("minute")

        cutoff = int(match["minute"].median())

        partial = match[
            match["minute"] <= cutoff
        ].copy()

        calculated = add_temporal_features(partial)

        expected = enriched[
            (enriched["match_id"] == match_id)
            & (enriched["minute"] <= cutoff)
        ].reset_index(drop=True)

        pd.testing.assert_frame_equal(
            calculated[TEMPORAL_FEATURES],
            expected[TEMPORAL_FEATURES],
        )

    print("Validación de características: correcta")
    print("Comprobación de dependencia futura: correcta")


def main():

    original = pd.read_csv(INPUT_PATH)

    print("=== INGENIERÍA DE CARACTERÍSTICAS TEMPORALES ===")

    print("\nDataset original")
    print("Partidas:", original["match_id"].nunique())
    print("Observaciones:", len(original))
    print("Columnas:", len(original.columns))

    enriched = add_temporal_features(original)

    validate_features(original, enriched)

    print("\nDataset ampliado")
    print("Partidas:", enriched["match_id"].nunique())
    print("Observaciones:", len(enriched))
    print("Columnas:", len(enriched.columns))

    print("\nNuevas características:")

    for feature in TEMPORAL_FEATURES:

        print(
            f"{feature}: "
            f"min={enriched[feature].min():.2f}, "
            f"max={enriched[feature].max():.2f}, "
            f"mean={enriched[feature].mean():.2f}"
        )

    enriched.to_csv(OUTPUT_PATH, index=False)

    print("\nDataset guardado:", OUTPUT_PATH)


if __name__ == "__main__":
    main()