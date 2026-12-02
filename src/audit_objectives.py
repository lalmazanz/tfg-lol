
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
DATASET_PATH = Path("data/processed/dataset_16_20.csv")

df = pd.read_csv(DATASET_PATH)

event_types = Counter()
monster_types = Counter()
monster_subtypes = Counter()
building_types = Counter()
building_fields = defaultdict(Counter)
monster_fields = defaultdict(Counter)

examples = {}

for match_id in sorted(df["match_id"].unique()):
    path = RAW_DIR / match_id / "timeline.json"

    with open(path, encoding="utf-8") as f:
        timeline = json.load(f)

    for frame in timeline["info"]["frames"]:
        for event in frame.get("events", []):
            event_type = event.get("type")
            event_types[event_type] += 1

            if event_type == "ELITE_MONSTER_KILL":
                monster = event.get("monsterType")
                subtype = event.get("monsterSubType")

                monster_types[monster] += 1
                monster_subtypes[(monster, subtype)] += 1

                for key, value in event.items():
                    monster_fields[key][str(value)] += 1

                if monster not in examples:
                    examples[monster] = event

            elif event_type == "BUILDING_KILL":
                building = event.get("buildingType")
                building_types[building] += 1

                for key, value in event.items():
                    building_fields[key][str(value)] += 1

                if building not in examples:
                    examples[building] = event

print("\n=== PARTIDAS ANALIZADAS ===")
print(df["match_id"].nunique())

print("\n=== MONSTRUOS ÉLITE ===")
for name, count in monster_types.most_common():
    print(name, count)

print("\n=== SUBTIPOS DE MONSTRUOS ===")
for name, count in monster_subtypes.most_common():
    print(name, count)

print("\n=== EDIFICIOS DESTRUIDOS ===")
for name, count in building_types.most_common():
    print(name, count)

print("\n=== CAMPOS DE OBJETIVOS NEUTRALES ===")
for key, values in monster_fields.items():
    print(key, ":", len(values), "valores diferentes")

print("\n=== CAMPOS DE EDIFICIOS ===")
for key, values in building_fields.items():
    print(key, ":", len(values), "valores diferentes")

print("\n=== EJEMPLOS REALES ===")
for name, event in examples.items():
    print("\n", name)
    print(json.dumps(event, indent=2, ensure_ascii=False))
