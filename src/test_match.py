
import json
import os
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("RIOT_API_KEY")

if not API_KEY:
    raise ValueError("Falta RIOT_API_KEY en .env")

HEADERS = {"X-Riot-Token": API_KEY}
PLATFORM = "https://euw1.api.riotgames.com"
REGION = "https://europe.api.riotgames.com"


def get_json(url, params=None):
    response = requests.get(
        url,
        headers=HEADERS,
        params=params,
        timeout=30
    )
    print("HTTP:", response.status_code)

    if response.status_code != 200:
        raise RuntimeError(
            f"Error {response.status_code}: "
            f"{response.text[:300]}"
        )

    return response.json()


# 1. Obtener jugadores Challenger
league = get_json(
    f"{PLATFORM}/lol/league/v4/"
    "challengerleagues/by-queue/RANKED_SOLO_5x5"
)

entries = league["entries"]

# 2. Seleccionar un jugador con PUUID
player = next(
    (p for p in entries if p.get("puuid")),
    None
)

if player is None:
    raise RuntimeError(
        "La respuesta no contiene PUUID. "
        "Hay que revisar el esquema recibido."
    )

puuid = player["puuid"]

# 3. Obtener partidas clasificatorias
match_ids = get_json(
    f"{REGION}/lol/match/v5/"
    f"matches/by-puuid/{puuid}/ids",
    params={"queue": 420, "count": 5}
)

if not match_ids:
    raise RuntimeError("No se encontraron partidas.")

match_id = match_ids[0]
print("Partida seleccionada:", match_id)

# 4. Descargar partida y timeline
match = get_json(
    f"{REGION}/lol/match/v5/matches/{match_id}"
)

timeline = get_json(
    f"{REGION}/lol/match/v5/"
    f"matches/{match_id}/timeline"
)

# 5. Guardar JSON originales
output_dir = Path("data/raw") / match_id
output_dir.mkdir(parents=True, exist_ok=True)

for name, data in [
    ("match.json", match),
    ("timeline.json", timeline)
]:
    with open(
        output_dir / name,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

# 6. Inspección inicial
print("\nRESUMEN")
print("Match ID:", match_id)
print("Versión:", match["info"].get("gameVersion"))
print("Duración:", match["info"].get("gameDuration"))
print("Participantes:", len(match["info"]["participants"]))
print("Frames:", len(timeline["info"]["frames"]))
print("\nArchivos guardados en:", output_dir)
