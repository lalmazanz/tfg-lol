
import json
from collections import Counter
from pathlib import Path

MATCH_ID = "EUW1_8012552007"
DATA_DIR = Path("data/raw") / MATCH_ID

with open(DATA_DIR / "match.json", encoding="utf-8") as f:
    match = json.load(f)

with open(DATA_DIR / "timeline.json", encoding="utf-8") as f:
    timeline = json.load(f)

frames = timeline["info"]["frames"]

# 1. Información temporal
print("\n=== FRAMES TEMPORALES ===")

for i in sorted({0, 1, len(frames) // 2, len(frames) - 1}):
    frame = frames[i]
    print(
        f"Frame {i}: "
        f"{frame['timestamp'] / 60000:.2f} min"
    )

# 2. Variables disponibles
print("\n=== VARIABLES POR PARTICIPANTE ===")

first_frame = next(
    (f for f in frames if f.get("participantFrames")),
    None
)

if first_frame:
    participant = first_frame["participantFrames"]["1"]
    print(list(participant.keys()))

# 3. Tipos de eventos
print("\n=== TIPOS DE EVENTOS ===")

event_types = Counter(
    event["type"]
    for frame in frames
    for event in frame.get("events", [])
)

for event_type, count in event_types.most_common():
    print(f"{event_type}: {count}")

# 4. Resultado final
print("\n=== EQUIPO GANADOR ===")

for team in match["info"]["teams"]:
    print(
        f"Equipo {team['teamId']} | "
        f"Victoria: {team['win']}"
    )

print("\nInspección finalizada.")
