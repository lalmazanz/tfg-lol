
import json
from pathlib import Path

import pandas as pd

DATASET = Path("data/processed/dataset_16_20.csv")
MANIFEST = Path("data/sampling_16_20.json")
EXCLUSIONS = Path("data/processed/excluded_matches.csv")

df = pd.read_csv(DATASET)

with open(MANIFEST, encoding="utf-8") as f:
    manifest = json.load(f)

selected_ids = set(manifest)

excluded_ids = set()

if EXCLUSIONS.exists():
    exclusions = pd.read_csv(EXCLUSIONS)
    excluded_ids = set(exclusions["match_id"].dropna())

dataset_ids = set(df["match_id"])

print("=== VALIDACIÓN GLOBAL ===")

print("Partidas seleccionadas:", len(selected_ids))
print("Partidas procesadas:", len(dataset_ids))
print("Partidas excluidas:", len(excluded_ids))
print("Observaciones temporales:", len(df))
print("Columnas:", len(df.columns))

duplicates = df.duplicated(["match_id", "minute"]).sum()
nulls = df.isna().sum().sum()

invalid_labels = (
    df.groupby("match_id")["blue_win"].nunique() != 1
).sum()

invalid_minutes = (df["minute"] < 1).sum()
invalid_targets = (~df["blue_win"].isin([0, 1])).sum()

print("\n=== CALIDAD ===")
print("Duplicados:", duplicates)
print("Valores nulos:", nulls)
print("Partidas con etiquetas inconsistentes:", invalid_labels)
print("Minutos inválidos:", invalid_minutes)
print("Etiquetas no binarias:", invalid_targets)

print("\n=== DISTRIBUCIÓN ===")

wins = df.groupby("match_id")["blue_win"].first()

print("Victorias azules:", (wins == 1).sum())
print("Victorias rojas:", (wins == 0).sum())

print("\n=== OBSERVACIONES POR PARTIDA ===")

observations = df.groupby("match_id").size()

print(observations.describe().round(2))

print("\n=== COMPROBACIONES ===")

assert not df.empty
assert duplicates == 0
assert nulls == 0
assert invalid_labels == 0
assert invalid_minutes == 0
assert invalid_targets == 0

assert not (dataset_ids & excluded_ids)
assert dataset_ids | excluded_ids == selected_ids

print("Todas las comprobaciones superadas.")
