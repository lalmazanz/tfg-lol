
import hashlib
import json
import os
import random
import time
from collections import Counter, deque
from itertools import zip_longest
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("RIOT_API_KEY")

if not API_KEY:
    raise RuntimeError("Falta RIOT_API_KEY en .env")

PLATFORM = "https://euw1.api.riotgames.com"
REGION = "https://europe.api.riotgames.com"

TARGET_PATCH = "16.20"
TARGET_MATCHES = 3000
QUEUE_ID = 420

MATCHES_PER_PLAYER = 60
MAX_MATCHES_PER_SOURCE = 5

RAW_DIR = Path("data/raw")
MANIFEST = Path("data/sampling_16_20.json")
SOURCES = Path("data/sampling_sources_16_20.json")

RAW_DIR.mkdir(parents=True, exist_ok=True)

session = requests.Session()
session.headers.update({"X-Riot-Token": API_KEY})

history = deque()


def rate_limit():
    while True:
        now = time.monotonic()

        while history and now - history[0] >= 120:
            history.popleft()

        recent = [t for t in history if now - t < 1]

        if len(recent) >= 15:
            delay = 1 - (now - recent[0]) + 0.05
        elif len(history) >= 90:
            delay = 120 - (now - history[0]) + 0.05
        else:
            history.append(now)
            return

        time.sleep(max(delay, 0.05))


def get_json(url, params=None):
    for attempt in range(6):
        rate_limit()

        try:
            response = session.get(
                url,
                params=params,
                timeout=30
            )
        except requests.RequestException:
            if attempt == 5:
                raise

            time.sleep(min(2 ** attempt, 30))
            continue

        if response.status_code == 200:
            return response.json()

        if response.status_code == 404:
            return None

        if response.status_code == 429:
            retry = response.headers.get("Retry-After", "120")

            try:
                delay = max(float(retry), 1) + 1
            except ValueError:
                delay = 121

            print(f"Rate limit: esperando {delay:.0f}s")
            time.sleep(delay)
            continue

        if response.status_code in (401, 403):
            raise RuntimeError(
                f"Error de autenticación: {response.status_code}"
            )

        if response.status_code >= 500:
            time.sleep(min(2 ** attempt, 30))
            continue

        raise RuntimeError(
            f"HTTP {response.status_code}: "
            f"{response.text[:300]}"
        )

    raise RuntimeError("Se agotaron los reintentos")


def save_json(path, data):
    temporary = path.with_suffix(".tmp")

    with open(temporary, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    temporary.replace(path)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def source_id(puuid):
    return hashlib.sha256(
        puuid.encode("utf-8")
    ).hexdigest()


def valid_match(match, match_id):
    if not match:
        return False

    info = match.get("info", {})
    metadata = match.get("metadata", {})

    return (
        info.get("gameVersion", "").startswith(
            TARGET_PATCH + "."
        )
        and info.get("queueId") == QUEUE_ID
        and metadata.get("matchId") == match_id
        and len(info.get("participants", [])) == 10
    )


def valid_saved(match_id):
    folder = RAW_DIR / match_id
    match_path = folder / "match.json"
    timeline_path = folder / "timeline.json"

    if not match_path.exists() or not timeline_path.exists():
        return False

    try:
        match = load_json(match_path)
        timeline = load_json(timeline_path)

        return (
            valid_match(match, match_id)
            and timeline.get("metadata", {}).get("matchId")
            == match_id
            and bool(timeline.get("info", {}).get("frames"))
        )
    except (OSError, ValueError, TypeError, KeyError):
        return False


def get_league_players(endpoint, rank):
    league = get_json(
        f"{PLATFORM}/lol/league/v4/"
        f"{endpoint}/by-queue/RANKED_SOLO_5x5"
    )

    if not league:
        raise RuntimeError(
            f"No se pudo consultar la liga {rank}"
        )

    players = {
        entry["puuid"]
        for entry in league.get("entries", [])
        if entry.get("puuid")
    }

    result = sorted(players)

    random.Random(42).shuffle(result)

    print(f"{rank}: {len(result)} jugadores disponibles")

    return [(puuid, rank) for puuid in result]


def get_candidates():
    challenger = get_league_players(
        "challengerleagues",
        "CHALLENGER"
    )

    grandmaster = get_league_players(
        "grandmasterleagues",
        "GRANDMASTER"
    )

    candidates = []

    for pair in zip_longest(challenger, grandmaster):
        for item in pair:
            if item is not None:
                candidates.append(item)

    unique = []
    seen_puuids = set()

    for puuid, rank in candidates:
        if puuid in seen_puuids:
            continue

        seen_puuids.add(puuid)
        unique.append((puuid, rank))

    print("Jugadores de origen disponibles:", len(unique))

    return unique


def load_state():
    manifest = load_json(MANIFEST) if MANIFEST.exists() else {}
    sources = load_json(SOURCES) if SOURCES.exists() else {}

    for match_id in manifest:
        if match_id not in sources:
            sources[match_id] = "CHALLENGER"

    invalid = [
        match_id
        for match_id in manifest
        if not valid_saved(match_id)
    ]

    if invalid:
        raise RuntimeError(
            f"Hay {len(invalid)} partidas del manifiesto "
            "con archivos ausentes o inválidos. "
            f"Primera: {invalid[0]}"
        )

    sources = {
        match_id: sources[match_id]
        for match_id in manifest
    }

    save_json(SOURCES, sources)

    return manifest, sources


def participant_stats(match_ids):
    counts = Counter()

    for match_id in match_ids:
        match = load_json(
            RAW_DIR / match_id / "match.json"
        )

        for participant in match["info"]["participants"]:
            counts[participant["puuid"]] += 1

    return counts


def main():
    manifest, sources = load_state()

    seen = set(manifest)
    checked_ids = set()
    source_counts = Counter(manifest.values())
    consulted = set()
    histories = {}

    print("=== DESCARGA DISTRIBUIDA ===")
    print("Partidas existentes:", len(seen))
    print("Objetivo:", TARGET_MATCHES)
    print("Parche:", TARGET_PATCH)
    print("Rangos: Challenger y Grandmaster")

    if len(seen) >= TARGET_MATCHES:
        print("Objetivo ya alcanzado.")
        return

    candidates = get_candidates()

    accepted_new = Counter()
    rejected = Counter()

    for round_index in range(MATCHES_PER_PLAYER):
        if len(seen) >= TARGET_MATCHES:
            break

        for puuid, rank in candidates:
            if len(seen) >= TARGET_MATCHES:
                break

            sid = source_id(puuid)

            if source_counts[sid] >= MAX_MATCHES_PER_SOURCE:
                continue

            if puuid not in histories:
                match_ids = get_json(
                    f"{REGION}/lol/match/v5/"
                    f"matches/by-puuid/{puuid}/ids",
                    params={
                        "queue": QUEUE_ID,
                        "count": MATCHES_PER_PLAYER
                    }
                )

                histories[puuid] = match_ids or []
                consulted.add(puuid)

            match_ids = histories[puuid]

            if round_index >= len(match_ids):
                continue

            match_id = match_ids[round_index]

            if match_id in seen or match_id in checked_ids:
                continue

            checked_ids.add(match_id)

            if not match_id.startswith("EUW1_"):
                rejected["region"] += 1
                continue

            match = get_json(
                f"{REGION}/lol/match/v5/matches/{match_id}"
            )

            if not valid_match(match, match_id):
                rejected["patch_queue_or_metadata"] += 1
                continue

            timeline = get_json(
                f"{REGION}/lol/match/v5/"
                f"matches/{match_id}/timeline"
            )

            if not timeline:
                rejected["missing_timeline"] += 1
                continue

            if (
                timeline.get("metadata", {}).get("matchId")
                != match_id
                or not timeline.get("info", {}).get("frames")
            ):
                rejected["invalid_timeline"] += 1
                continue

            folder = RAW_DIR / match_id
            folder.mkdir(parents=True, exist_ok=True)

            save_json(folder / "match.json", match)
            save_json(folder / "timeline.json", timeline)

            manifest[match_id] = sid
            sources[match_id] = rank

            save_json(MANIFEST, manifest)
            save_json(SOURCES, sources)

            seen.add(match_id)
            source_counts[sid] += 1
            accepted_new[rank] += 1

            print(
                f"[{len(seen)}/{TARGET_MATCHES}] "
                f"{match_id} | {rank} | "
                f"Orígenes: {len(source_counts)}",
                flush=True
            )

    participants = participant_stats(seen)

    rank_counts = Counter(sources.values())

    print("\n=== RESUMEN ===")
    print("Partidas únicas:", len(seen))
    print("Partidas nuevas:", sum(accepted_new.values()))
    print("Jugadores consultados:", len(consulted))
    print("Jugadores de origen utilizados:", len(source_counts))
    print("Participantes únicos:", len(participants))
    print(
        "Máxima aparición de un participante:",
        max(participants.values(), default=0)
    )

    print("\n=== RANGO DEL JUGADOR DE ORIGEN ===")

    for rank in ("CHALLENGER", "GRANDMASTER"):
        print(f"{rank}: {rank_counts[rank]} partidas")

    print("\n=== DESCARTES EN ESTA EJECUCIÓN ===")

    for reason, count in sorted(rejected.items()):
        print(f"{reason}: {count}")

    print("\nObjetivo alcanzado:", len(seen) >= TARGET_MATCHES)


if __name__ == "__main__":
    main()
