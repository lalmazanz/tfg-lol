
import json
from pathlib import Path

MATCH_ID = "EUW1_8012552007"
DATA_DIR = Path("data/raw") / MATCH_ID

with open(DATA_DIR / "match.json", encoding="utf-8") as f:
    match = json.load(f)

with open(DATA_DIR / "timeline.json", encoding="utf-8") as f:
    timeline = json.load(f)

frames = timeline["info"]["frames"]

last_minute_timestamp = min(
    (
        frame["timestamp"]
        for frame in frames
        if 37500 <= frame["timestamp"] / 60000 * 1000 <= 38500
    ),
    default=None
)

if last_minute_timestamp is None:
    last_minute_timestamp = next(
        frame["timestamp"]
        for frame in frames
        if round(frame["timestamp"] / 60000) == 38
    )

events = sorted(
    (
        event
        for frame in frames
        for event in frame.get("events", [])
        if event["type"] == "BUILDING_KILL"
    ),
    key=lambda event: event["timestamp"]
)

print("\n=== EVENTOS DE ESTRUCTURAS ===")

for event in events:
    print({
        "minuto": round(event["timestamp"] / 60000, 2),
        "tipo": event.get("buildingType"),
        "equipo_afectado": event.get("teamId"),
        "killer_id": event.get("killerId"),
        "antes_del_corte": (
            event["timestamp"] <= last_minute_timestamp
        )
    })

print("\n=== COMPARACIÓN DE TORRES ===")

for cutoff_name, cutoff in [
    ("Minuto 38", last_minute_timestamp),
    ("Partida completa", float("inf"))
]:
    counts = {100: 0, 200: 0}

    for event in events:
        if (
            event["timestamp"] <= cutoff
            and event.get("buildingType") == "TOWER_BUILDING"
        ):
            victim_team = event.get("teamId")

            if victim_team in counts:
                counts[200 if victim_team == 100 else 100] += 1

    print(
        cutoff_name,
        "Azul:", counts[100],
        "Rojo:", counts[200],
        "Diferencia:", counts[100] - counts[200]
    )

print("\n=== ESTADÍSTICAS OFICIALES ===")

for team in match["info"]["teams"]:
    print(
        team["teamId"],
        team["objectives"]["tower"]["kills"]
    )
