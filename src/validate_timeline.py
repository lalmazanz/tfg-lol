
import json
import math
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
DATASET_PATH = Path("data/processed/dataset_16_20.csv")
REPORT_PATH = Path("data/processed/timeline_validation.csv")

FEATURES = [
    "gold_diff",
    "gold_diff_pct",
    "xp_diff",
    "cs_diff",
    "kill_diff",
    "tower_diff",
    "dragon_diff",
    "herald_diff",
    "baron_diff",
    "horde_diff",
    "inhibitor_diff",
    "blue_win"
]


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def get_team(participant_id):
    if not isinstance(participant_id, int):
        return None

    if 1 <= participant_id <= 5:
        return 100

    if 6 <= participant_id <= 10:
        return 200

    return None


def calculate_snapshot(frame, events, blue_win):
    timestamp = frame["timestamp"]

    resources = {
        100: {"gold": 0, "xp": 0, "cs": 0},
        200: {"gold": 0, "xp": 0, "cs": 0}
    }

    metrics = (
        "kills",
        "towers",
        "dragons",
        "heralds",
        "barons",
        "horde",
        "inhibitors"
    )

    objectives = {
        team: {metric: 0 for metric in metrics}
        for team in (100, 200)
    }

    for participant in frame["participantFrames"].values():
        team = get_team(participant["participantId"])

        if team is None:
            raise ValueError("Participante inválido")

        resources[team]["gold"] += participant["totalGold"]
        resources[team]["xp"] += participant["xp"]
        resources[team]["cs"] += (
            participant["minionsKilled"]
            + participant["jungleMinionsKilled"]
        )

    for event in events:
        if event["timestamp"] > timestamp:
            continue

        event_type = event.get("type")

        if event_type == "CHAMPION_KILL":
            team = get_team(event.get("killerId", 0))

            if team is not None:
                objectives[team]["kills"] += 1

        elif event_type == "BUILDING_KILL":
            victim = event.get("teamId")

            if victim not in (100, 200):
                continue

            team = 200 if victim == 100 else 100

            if event.get("buildingType") == "TOWER_BUILDING":
                objectives[team]["towers"] += 1

            elif event.get("buildingType") == "INHIBITOR_BUILDING":
                objectives[team]["inhibitors"] += 1

        elif event_type == "ELITE_MONSTER_KILL":
            team = event.get("killerTeamId")

            if team not in (100, 200):
                continue

            monster = event.get("monsterType")

            if monster == "DRAGON":
                objectives[team]["dragons"] += 1

            elif monster == "RIFTHERALD":
                objectives[team]["heralds"] += 1

            elif monster == "BARON_NASHOR":
                objectives[team]["barons"] += 1

            elif monster == "HORDE":
                objectives[team]["horde"] += 1

    blue_gold = resources[100]["gold"]
    red_gold = resources[200]["gold"]
    total_gold = blue_gold + red_gold

    if total_gold <= 0:
        raise ValueError("Oro total inválido")

    return {
        "gold_diff": blue_gold - red_gold,
        "gold_diff_pct": (blue_gold - red_gold) / total_gold,
        "xp_diff": resources[100]["xp"] - resources[200]["xp"],
        "cs_diff": resources[100]["cs"] - resources[200]["cs"],
        "kill_diff": (
            objectives[100]["kills"] - objectives[200]["kills"]
        ),
        "tower_diff": (
            objectives[100]["towers"] - objectives[200]["towers"]
        ),
        "dragon_diff": (
            objectives[100]["dragons"] - objectives[200]["dragons"]
        ),
        "herald_diff": (
            objectives[100]["heralds"] - objectives[200]["heralds"]
        ),
        "baron_diff": (
            objectives[100]["barons"] - objectives[200]["barons"]
        ),
        "horde_diff": (
            objectives[100]["horde"] - objectives[200]["horde"]
        ),
        "inhibitor_diff": (
            objectives[100]["inhibitors"]
            - objectives[200]["inhibitors"]
        ),
        "blue_win": blue_win
    }


def main():
    df = pd.read_csv(DATASET_PATH)

    discrepancies = []
    checked_rows = 0
    checked_matches = 0

    for match_id, group in df.groupby("match_id"):
        folder = RAW_DIR / match_id

        match = load_json(folder / "match.json")
        timeline = load_json(folder / "timeline.json")

        if match["metadata"]["matchId"] != match_id:
            raise ValueError(f"Partida incorrecta: {match_id}")

        if timeline["metadata"]["matchId"] != match_id:
            raise ValueError(f"Timeline incorrecta: {match_id}")

        blue_team = next(
            team
            for team in match["info"]["teams"]
            if team["teamId"] == 100
        )

        blue_win = int(blue_team["win"])
        duration_ms = match["info"]["gameDuration"] * 1000

        frames = timeline["info"]["frames"]

        events = [
            event
            for frame in frames
            for event in frame.get("events", [])
        ]

        valid_frames = {}

        for frame in frames:
            timestamp = frame["timestamp"]

            if timestamp == 0 or timestamp >= duration_ms:
                continue

            minute = round(timestamp / 60000)

            if minute < 1:
                continue

            if abs(timestamp - minute * 60000) > 5000:
                continue

            if minute in valid_frames:
                raise ValueError(
                    f"Frame duplicado: {match_id}, minuto {minute}"
                )

            valid_frames[minute] = frame

        csv_minutes = set(group["minute"].astype(int))
        timeline_minutes = set(valid_frames)

        for minute in sorted(csv_minutes ^ timeline_minutes):
            discrepancies.append({
                "match_id": match_id,
                "minute": minute,
                "feature": "minute",
                "expected": minute in timeline_minutes,
                "actual": minute in csv_minutes
            })

        for row in group.itertuples(index=False):
            minute = int(row.minute)

            if minute not in valid_frames:
                continue

            expected = calculate_snapshot(
                valid_frames[minute],
                events,
                blue_win
            )

            checked_rows += 1

            for feature in FEATURES:
                actual_value = getattr(row, feature)
                expected_value = expected[feature]

                matches = math.isclose(
                    float(actual_value),
                    float(expected_value),
                    rel_tol=1e-10,
                    abs_tol=1e-10
                )

                if not matches:
                    discrepancies.append({
                        "match_id": match_id,
                        "minute": minute,
                        "feature": feature,
                        "expected": expected_value,
                        "actual": actual_value
                    })

        checked_matches += 1

    report = pd.DataFrame(
        discrepancies,
        columns=[
            "match_id",
            "minute",
            "feature",
            "expected",
            "actual"
        ]
    )

    report.to_csv(REPORT_PATH, index=False)

    print("\n=== VALIDACIÓN TEMPORAL AMPLIADA ===")
    print("Partidas verificadas:", checked_matches)
    print("Observaciones del CSV:", len(df))
    print("Observaciones contrastadas:", checked_rows)
    print("Variables contrastadas:", len(FEATURES))
    print("Discrepancias:", len(report))

    if not report.empty:
        print("\n=== PRIMERAS DISCREPANCIAS ===")
        print(report.head(20).to_string(index=False))
        raise AssertionError("Validación no superada")

    if checked_rows != len(df):
        raise AssertionError(
            "No se han comprobado todas las observaciones"
        )

    print("\nTodas las comprobaciones superadas.")
    print("Informe:", REPORT_PATH)


if __name__ == "__main__":
    main()
