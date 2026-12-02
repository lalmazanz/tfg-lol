
import json
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
DATASET = Path("data/processed/dataset_16_20.csv")
OUTPUT = Path("data/processed/event_validation.csv")

df = pd.read_csv(DATASET)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def participant_team(participant_id):
    if not isinstance(participant_id, int):
        return None

    if 1 <= participant_id <= 5:
        return 100

    if 6 <= participant_id <= 10:
        return 200

    return None


def validate_match(match_id):
    folder = RAW_DIR / match_id

    match = load_json(folder / "match.json")
    timeline = load_json(folder / "timeline.json")

    participants = match["info"]["participants"]

    official = {
        100: {"kills": 0, "towers": 0, "dragons": 0},
        200: {"kills": 0, "towers": 0, "dragons": 0}
    }

    calculated = {
        100: {"kills": 0, "towers": 0, "dragons": 0},
        200: {"kills": 0, "towers": 0, "dragons": 0}
    }

    for participant in participants:
        team = participant["teamId"]
        official[team]["kills"] += participant["kills"]

    for team in match["info"]["teams"]:
        team_id = team["teamId"]
        official[team_id]["towers"] = (
            team["objectives"]["tower"]["kills"]
        )
        official[team_id]["dragons"] = (
            team["objectives"]["dragon"]["kills"]
        )

    events = [
        event
        for frame in timeline["info"]["frames"]
        for event in frame.get("events", [])
    ]

    for event in events:
        event_type = event["type"]

        if event_type == "CHAMPION_KILL":
            killer_team = participant_team(
                event.get("killerId", 0)
            )

            if killer_team is not None:
                calculated[killer_team]["kills"] += 1

        elif event_type == "BUILDING_KILL":
            if event.get("buildingType") == "TOWER_BUILDING":
                victim_team = event.get("teamId")

                if victim_team in (100, 200):
                    killer_team = (
                        200 if victim_team == 100 else 100
                    )
                    calculated[killer_team]["towers"] += 1

        elif event_type == "ELITE_MONSTER_KILL":
            if event.get("monsterType") == "DRAGON":
                killer_team = event.get("killerTeamId")

                if killer_team in (100, 200):
                    calculated[killer_team]["dragons"] += 1

    result = {"match_id": match_id}

    for metric in ("kills", "towers", "dragons"):
        for team in (100, 200):
            result[f"{metric}_{team}_official"] = (
                official[team][metric]
            )
            result[f"{metric}_{team}_calculated"] = (
                calculated[team][metric]
            )
            result[f"{metric}_{team}_match"] = (
                official[team][metric]
                == calculated[team][metric]
            )

    return result


results = []

for match_id in sorted(df["match_id"].unique()):
    results.append(validate_match(match_id))

validation = pd.DataFrame(results)
validation.to_csv(OUTPUT, index=False)

print("\n=== VALIDACIÓN DE EVENTOS ===")
print("Partidas analizadas:", len(validation))

for metric in ("kills", "towers", "dragons"):
    columns = [
        f"{metric}_{team}_match"
        for team in (100, 200)
    ]

    correct = validation[columns].all(axis=1)

    print(f"\n{metric.upper()}")
    print("Partidas correctas:", int(correct.sum()))
    print("Partidas discrepantes:", int((~correct).sum()))

    if not correct.all():
        print(
            validation.loc[
                ~correct,
                ["match_id"] + [
                    f"{metric}_{team}_{suffix}"
                    for team in (100, 200)
                    for suffix in ("official", "calculated")
                ]
            ].head(10).to_string(index=False)
        )

print("\nInforme guardado en:", OUTPUT)
