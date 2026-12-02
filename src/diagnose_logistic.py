
import platform
import warnings

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.special import expit

DATASET = "data/processed/dataset_16_20.csv"
SPLITS = "data/processed/match_splits.csv"

FEATURES = {
    "basic": [
        "minute", "gold_diff", "gold_diff_pct",
        "xp_diff", "cs_diff", "kill_diff",
        "tower_diff", "dragon_diff"
    ],
    "extended": [
        "minute", "gold_diff", "gold_diff_pct",
        "xp_diff", "cs_diff", "kill_diff",
        "tower_diff", "dragon_diff",
        "herald_diff", "baron_diff",
        "horde_diff", "inhibitor_diff"
    ]
}


def inspect(name, df):
    pipeline = joblib.load(
        f"models/logistic_{name}.joblib"
    )

    features = FEATURES[name]
    scaler = pipeline.named_steps["scaler"]
    model = pipeline.named_steps["model"]

    X = df[features].to_numpy(dtype=np.float64)
    X_scaled = scaler.transform(X)

    coef = model.coef_[0]
    intercept = float(model.intercept_[0])

    print(f"\n=== {name.upper()} ===")
    print("Datos finitos:", np.isfinite(X).all())
    print(
        "Datos escalados finitos:",
        np.isfinite(X_scaled).all()
    )
    print("Coeficientes finitos:", np.isfinite(coef).all())
    print("Intercepto finito:", np.isfinite(intercept))
    print(
        "Máximo absoluto escalado:",
        float(np.max(np.abs(X_scaled)))
    )
    print(
        "Máximo coeficiente absoluto:",
        float(np.max(np.abs(coef)))
    )

    scores = np.einsum(
        "ij,j->i", X_scaled, coef
    ) + intercept

    manual_prob = expit(scores)

    print("Scores finitos:", np.isfinite(scores).all())
    print(
        "Scores mínimo y máximo:",
        float(scores.min()),
        float(scores.max())
    )

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", RuntimeWarning)
        sklearn_prob = pipeline.predict_proba(
            df[features]
        )[:, 1].copy()

    print("Avisos en predict_proba:", len(captured))

    for warning in captured:
        print(
            type(warning.message).__name__,
            str(warning.message)
        )

    print(
        "Probabilidades finitas:",
        np.isfinite(sklearn_prob).all()
    )

    print(
        "Probabilidad manual finita:",
        np.isfinite(manual_prob).all()
    )

    if (
        np.isfinite(sklearn_prob).all()
        and np.isfinite(manual_prob).all()
    ):
        difference = np.max(
            np.abs(sklearn_prob - manual_prob)
        )

        print(
            "Máxima diferencia entre métodos:",
            float(difference)
        )

    print(
        "Rango de probabilidades sklearn:",
        float(sklearn_prob.min()),
        float(sklearn_prob.max())
    )


def main():
    print("=== ENTORNO ===")
    print("Python:", platform.python_version())
    print("NumPy:", np.__version__)
    print("SciPy:", scipy.__version__)
    print("scikit-learn:", sklearn.__version__)

    df = pd.read_csv(DATASET)
    splits = pd.read_csv(SPLITS)

    validation_ids = set(
        splits.loc[
            splits["split"] == "validation",
            "match_id"
        ]
    )

    validation = df[
        df["match_id"].isin(validation_ids)
    ].copy()

    print("Observaciones validación:", len(validation))

    for name in FEATURES:
        inspect(name, validation)


if __name__ == "__main__":
    main()
