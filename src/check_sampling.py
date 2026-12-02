
import json
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
MANIFEST = Path("data/sampling_16_20.json")
DATASET = Path("data/processed/dataset_16_20.csv")

with open(MANIFEST, encoding="utf-8") as f:
    manifest = json.load(f)

selected_ids = set(manifest.keys())

stored_ids = {
    folder.name
    for folder in RAW_DIR.iterdir()
    if folder.is_dir()
    and (folder / "match.json").exists()
    and (folder / "timeline.json").exists()
}

df = pd.read_csv(DATASET)
dataset_ids = set(df["match_id"].unique())

print("=== AUDITORÍA DEL MUESTREO ===")
print("Partidas seleccionadas:", len(selected_ids))
print("Partidas almacenadas:", len(stored_ids))
print("Partidas en dataset:", len(dataset_ids))

print("\n=== DISCREPANCIAS ===")
print(
    "Almacenadas fuera del muestreo:",
    len(stored_ids - selected_ids)
)
print(
    "Procesadas fuera del muestreo:",
    len(dataset_ids - selected_ids)
)
print(
    "Seleccionadas ausentes del dataset:",
    len(selected_ids - dataset_ids)
)

print("\n=== OBSERVACIONES ===")
print(
    "Filas de partidas seleccionadas:",
    df["match_id"].isin(selected_ids).sum()
)
print(
    "Filas de partidas no seleccionadas:",
    (~df["match_id"].isin(selected_ids)).sum()
)
EXCLUSIONS = Path("data/processed/excluded_matches.csv")

excluded_ids = set()

if EXCLUSIONS.exists():
    exclusions = pd.read_csv(EXCLUSIONS)
    excluded_ids = set(exclusions["match_id"].dropna())

print("\n=== EXCLUSIONES JUSTIFICADAS ===")
print("Partidas excluidas:", len(excluded_ids))

unaccounted = selected_ids - dataset_ids - excluded_ids

print("Partidas sin justificar:", len(unaccounted))

assert not unaccounted, (
    f"Hay {len(unaccounted)} partidas sin justificar"
)

assert not (dataset_ids & excluded_ids), (
    "Una partida aparece como aceptada y excluida"
)