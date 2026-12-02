
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATASET = Path("data/processed/dataset_16_20.csv")
OUTPUT = Path("data/processed/match_splits.csv")
RANDOM_STATE = 42

df = pd.read_csv(DATASET)

matches = (
    df.groupby("match_id", as_index=False)
    .agg(blue_win=("blue_win", "first"))
)

if (df.groupby("match_id")["blue_win"].nunique() != 1).any():
    raise ValueError("Hay etiquetas inconsistentes por partida")

train_ids, temp_ids = train_test_split(
    matches,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=matches["blue_win"]
)

val_ids, test_ids = train_test_split(
    temp_ids,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=temp_ids["blue_win"]
)

train_ids = train_ids.copy()
val_ids = val_ids.copy()
test_ids = test_ids.copy()

train_ids["split"] = "train"
val_ids["split"] = "validation"
test_ids["split"] = "test"

splits = pd.concat(
    [train_ids, val_ids, test_ids],
    ignore_index=True
)

if splits["match_id"].duplicated().any():
    raise ValueError("Una partida aparece en varios conjuntos")

if set(splits["match_id"]) != set(matches["match_id"]):
    raise ValueError("Faltan partidas en la división")

splits.to_csv(OUTPUT, index=False)

print("\n=== DIVISIÓN POR PARTIDAS ===")

for name in ("train", "validation", "test"):
    subset = splits[splits["split"] == name]
    rows = df["match_id"].isin(subset["match_id"]).sum()

    print(f"\n{name.upper()}")
    print("Partidas:", len(subset))
    print("Observaciones:", rows)
    print("Victorias azules:", int(subset["blue_win"].sum()))
    print(
        "Porcentaje de victorias azules:",
        round(100 * subset["blue_win"].mean(), 2)
    )

print("\nArchivo generado:", OUTPUT)
