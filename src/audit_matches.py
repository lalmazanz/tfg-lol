
import json
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
MANIFEST = Path("data/sampling_16_20.json")
DATASET = Path("data/processed/dataset_16_20.csv")

with open(MANIFEST, encoding="utf-8") as f:
    manifest = json.load(f)

df = pd.read_csv(DATASET)

records = []

for match_id in sorted(manifest):
    folder = RAW_DIR / match_id

    with open(folder / "match.json", encoding="utf-8") as f:
        match = json.load(f)

    with open(folder / "timeline.json", encoding="utf-8") as f:
        timeline = json.load(f)

    info = match["info"]
    frames = timeline["info"]["frames"]

    records.append({
        "match_id": match_id,
        "duration_min": round(
            info["gameDuration"] / 60, 2
        ),
        "frames": len(frames),
        "observations": int(
            (df["match_id"] == match_id).sum()
        ),
        "game_end_timestamp": info.get("gameEndTimestamp"),
        "early_surrender": any(
            p.get("gameEndedInEarlySurrender", False)
            for p in info["participants"]
        ),
        "surrender": any(
            p.get("gameEndedInSurrender", False)
            for p in info["participants"]
        )
    })

audit = pd.DataFrame(records)

print("\n=== DURACIÓN DE LAS PARTIDAS ===")
print(audit["duration_min"].describe())

print("\n=== PARTIDAS DE MENOS DE 15 MINUTOS ===")
print(
    audit[audit["duration_min"] < 15]
    .to_string(index=False)
)

print("\n=== PARTIDAS CON MENOS DE 10 OBSERVACIONES ===")
print(
    audit[audit["observations"] < 10]
    .to_string(index=False)
)

print("\n=== RENDICIONES ===")
print("Early surrender:", audit["early_surrender"].sum())
print("Surrender:", audit["surrender"].sum())

output = Path("data/processed/audit_matches.csv")
audit.to_csv(output, index=False)

print("\nAuditoría guardada en:", output)
