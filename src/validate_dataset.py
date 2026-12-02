
import json
from pathlib import Path

import pandas as pd

MATCH_ID = "EUW1_8012552007"
BASE_DIR = Path("data/raw") / MATCH_ID

with open(BASE_DIR / "match.json", encoding="utf-8") as f:
    match = json.load(f)

with open(BASE_DIR / "timeline.json", encoding="utf-8") as f:
    timeline = json.load(f)

df = pd.read_csv(
    Path("data/processed") / f"{MATCH_ID}.csv"
)

teams = {
    team["teamId"]: team
    for team in match["info"]["teams"]
}

participants = match["info"]["participants"]

blue_kills = sum(
    p["kills"] for p in participants
    if p["teamId"] == 100
)

red_kills = sum(
    p["kills"] for p in participants
    if p["teamId"] == 200
)

blue_towers = teams[100]["objectives"]["tower"]["kills"]
red_towers = teams[200]["objectives"]["tower"]["kills"]

blue_dragons = teams[100]["objectives"]["dragon"]["kills"]
red_dragons = teams[200]["objectives"]["dragon"]["kills"]

print("\n=== VALIDACIÓN DEL DATASET ===")

print("Filas:", len(df))
print("Minutos únicos:", df["minute"].nunique())
print("Duplicados:", df.duplicated(["match_id", "minute"]).sum())
print("Valores nulos:", df.isna().sum().sum())

print("\n=== RESULTADOS FINALES RIOT ===")

print("Diferencia de kills:", blue_kills - red_kills)
print("Diferencia de torres:", blue_towers - red_towers)
print("Diferencia de dragones:", blue_dragons - red_dragons)

print("\n=== ÚLTIMA OBSERVACIÓN ===")

print(
    df[[
        "minute",
        "kill_diff",
        "tower_diff",
        "dragon_diff"
    ]].tail(1).to_string(index=False)
)

print("\n=== COMPROBACIONES ===")

assert not df.empty
assert df["minute"].is_unique
assert df["match_id"].nunique() == 1
assert df.isna().sum().sum() == 0
assert df["blue_win"].nunique() == 1

print("Comprobaciones estructurales superadas.")
