
import json
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")
MANIFEST_PATH = Path("data/sampling_16_20.json")

TARGET_PATCH = "16.20"
QUEUE_ID = 420

COLUMNS = [
    "match_id",
    "minute",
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


def get_winner(info):
    blue_team = next(
        team
        for team in info["teams"]
        if team["teamId"] == 100
    )

    return int(blue_team["win"])


def process_event(event, objectives):
    event_type = event.get("type")

    if event_type == "CHAMPION_KILL":
        team = get_team(event.get("killerId", 0))

        if team is not None:
            objectives[team]["kills"] += 1

    elif event_type == "BUILDING_KILL":
        building_type = event.get("buildingType")
        victim_team = event.get("teamId")

        if victim_team not in (100, 200):
            return

        team = 200 if victim_team == 100 else 100

        if building_type == "TOWER_BUILDING":
            objectives[team]["towers"] += 1

        elif building_type == "INHIBITOR_BUILDING":
            objectives[team]["inhibitors"] += 1

    elif event_type == "ELITE_MONSTER_KILL":
        team = event.get("killerTeamId")

        if team not in (100, 200):
            return

        monster = event.get("monsterType")

        if monster == "DRAGON":
            objectives[team]["dragons"] += 1

        elif monster == "RIFTHERALD":
            objectives[team]["heralds"] += 1

        elif monster == "BARON_NASHOR":
            objectives[team]["barons"] += 1

        elif monster == "HORDE":
            objectives[team]["horde"] += 1


def process_match(folder):
    match = load_json(folder / "match.json")
    timeline = load_json(folder / "timeline.json")

    info = match["info"]
    match_id = match["metadata"]["matchId"]

    if match_id != folder.name:
        raise ValueError(f"Identificador incorrecto: {folder.name}")

    if not info["gameVersion"].startswith(TARGET_PATCH + "."):
        raise ValueError(f"Parche incorrecto: {match_id}")

    if info["queueId"] != QUEUE_ID:
        raise ValueError(f"Cola incorrecta: {match_id}")

    if timeline["metadata"]["matchId"] != match_id:
        raise ValueError(f"Timeline incorrecta: {match_id}")

    if any(
        participant.get("gameEndedInEarlySurrender", False)
        for participant in info["participants"]
    ):
        return [], "early_surrender"

    blue_win = get_winner(info)
    duration_ms = info["gameDuration"] * 1000

    frames = sorted(
        timeline["info"]["frames"],
        key=lambda frame: frame["timestamp"]
    )

    events = sorted(
        [
            event
            for frame in frames
            for event in frame.get("events", [])
        ],
        key=lambda event: event["timestamp"]
    )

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

    rows = []
    event_index = 0

    for frame in frames:
        timestamp = frame["timestamp"]

        if timestamp == 0 or timestamp >= duration_ms:
            continue

        minute = round(timestamp / 60000)

        if minute < 1:
            continue

        if abs(timestamp - minute * 60000) > 5000:
            continue

        while (
            event_index < len(events)
            and events[event_index]["timestamp"] <= timestamp
        ):
            process_event(events[event_index], objectives)
            event_index += 1

        resources = {
            100: {"gold": 0, "xp": 0, "cs": 0},
            200: {"gold": 0, "xp": 0, "cs": 0}
        }

        for participant in frame["participantFrames"].values():
            team = get_team(participant["participantId"])

            if team is None:
                raise ValueError(
                    f"Participante inválido: {match_id}"
                )

            resources[team]["gold"] += participant["totalGold"]
            resources[team]["xp"] += participant["xp"]
            resources[team]["cs"] += (
                participant["minionsKilled"]
                + participant["jungleMinionsKilled"]
            )

        blue_gold = resources[100]["gold"]
        red_gold = resources[200]["gold"]

        gold_diff = blue_gold - red_gold
        total_gold = blue_gold + red_gold

        if total_gold <= 0:
            raise ValueError(
                f"Oro total inválido: {match_id}, minuto {minute}"
            )

        rows.append({
            "match_id": match_id,
            "minute": minute,
            "gold_diff": gold_diff,
            "gold_diff_pct": gold_diff / total_gold,
            "xp_diff": (
                resources[100]["xp"] - resources[200]["xp"]
            ),
            "cs_diff": (
                resources[100]["cs"] - resources[200]["cs"]
            ),
            "kill_diff": (
                objectives[100]["kills"]
                - objectives[200]["kills"]
            ),
            "tower_diff": (
                objectives[100]["towers"]
                - objectives[200]["towers"]
            ),
            "dragon_diff": (
                objectives[100]["dragons"]
                - objectives[200]["dragons"]
            ),
            "herald_diff": (
                objectives[100]["heralds"]
                - objectives[200]["heralds"]
            ),
            "baron_diff": (
                objectives[100]["barons"]
                - objectives[200]["barons"]
            ),
            "horde_diff": (
                objectives[100]["horde"]
                - objectives[200]["horde"]
            ),
            "inhibitor_diff": (
                objectives[100]["inhibitors"]
                - objectives[200]["inhibitors"]
            ),
            "blue_win": blue_win
        })

    if not rows:
        return [], "sin_observaciones"

    return rows, None


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = load_json(MANIFEST_PATH)
    selected_ids = set(manifest)

    if not selected_ids:
        raise RuntimeError("El manifiesto está vacío")

    all_rows = []
    accepted_ids = set()
    excluded = []

    print("=== CONSTRUCCIÓN DEL DATASET ===")
    print("Partidas seleccionadas:", len(selected_ids))
    print("Parche:", TARGET_PATCH)

    for index, match_id in enumerate(sorted(selected_ids), start=1):
        folder = RAW_DIR / match_id

        if not (
            (folder / "match.json").exists()
            and (folder / "timeline.json").exists()
        ):
            raise FileNotFoundError(
                f"Archivos incompletos: {match_id}"
            )

        rows, reason = process_match(folder)

        if reason is not None:
            excluded.append({
                "match_id": match_id,
                "reason": reason
            })

            print(
                f"[{index}/{len(selected_ids)}] "
                f"{match_id}: EXCLUIDA ({reason})"
            )
            continue

        all_rows.extend(rows)
        accepted_ids.add(match_id)

        print(
            f"[{index}/{len(selected_ids)}] "
            f"{match_id}: {len(rows)} observaciones"
        )

    if not all_rows:
        raise RuntimeError("No se generaron observaciones válidas")

    df = pd.DataFrame(all_rows, columns=COLUMNS)

    df = df.sort_values(
        ["match_id", "minute"]
    ).reset_index(drop=True)

    actual_ids = set(df["match_id"].unique())

    if actual_ids != accepted_ids:
        raise ValueError(
            "El dataset no coincide con las partidas aceptadas"
        )

    if accepted_ids.union(
        item["match_id"] for item in excluded
    ) != selected_ids:
        raise ValueError(
            "Hay partidas del manifiesto sin procesar"
        )

    if df.duplicated(["match_id", "minute"]).any():
        raise ValueError("Hay observaciones duplicadas")

    if df.isna().any().any():
        raise ValueError("Hay valores nulos")

    if (df["minute"] < 1).any():
        raise ValueError("Hay minutos inválidos")

    if not df["blue_win"].isin([0, 1]).all():
        raise ValueError("Hay etiquetas no binarias")

    if (
        df.groupby("match_id")["blue_win"].nunique() != 1
    ).any():
        raise ValueError("Hay etiquetas inconsistentes")

    if not df["gold_diff_pct"].between(-1, 1).all():
        raise ValueError("Hay diferencias relativas inválidas")

    dataset_path = OUTPUT_DIR / "dataset_16_20.csv"
    exclusions_path = OUTPUT_DIR / "excluded_matches.csv"

    df.to_csv(dataset_path, index=False)

    pd.DataFrame(
        excluded,
        columns=["match_id", "reason"]
    ).to_csv(exclusions_path, index=False)

    match_results = df.groupby("match_id")["blue_win"].first()

    print("\n=== RESUMEN DEL DATASET ===")
    print("Partidas seleccionadas:", len(selected_ids))
    print("Partidas aceptadas:", len(accepted_ids))
    print("Partidas excluidas:", len(excluded))
    print("Observaciones:", len(df))
    print("Columnas:", len(df.columns))
    print("Duplicados:", df.duplicated(
        ["match_id", "minute"]
    ).sum())
    print("Valores nulos:", df.isna().sum().sum())

    print("\n=== VICTORIAS ===")
    print("Azul:", int((match_results == 1).sum()))
    print("Rojo:", int((match_results == 0).sum()))

    print("\n=== NUEVAS CARACTERÍSTICAS ===")
    print(
        df[
            [
                "gold_diff_pct",
                "herald_diff",
                "baron_diff",
                "horde_diff",
                "inhibitor_diff"
            ]
        ].describe().to_string()
    )

    print("\n=== EXCLUSIONES ===")
    print(
        pd.Series(
            [item["reason"] for item in excluded]
        ).value_counts().to_string()
        if excluded else "Ninguna"
    )

    print("\nDataset:", dataset_path)
    print("Registro de exclusiones:", exclusions_path)


if __name__ == "__main__":
    main()
