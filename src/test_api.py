
import os

import requests
from dotenv import load_dotenv

# Cargar variables de entorno
load_dotenv()

API_KEY = os.getenv("RIOT_API_KEY")

if not API_KEY:
    raise ValueError("No se ha encontrado la API key en .env")

# Configuración de Riot Games
BASE_URL = "https://euw1.api.riotgames.com"

ENDPOINT = "/lol/league/v4/challengerleagues/by-queue/RANKED_SOLO_5x5"

url = BASE_URL + ENDPOINT

headers = {
    "X-Riot-Token": API_KEY
}

# Realizar petición
try:
    response = requests.get(
        url,
        headers=headers,
        timeout=30
    )

    print(f"Código HTTP: {response.status_code}")

    if response.status_code == 200:
        data = response.json()

        print("\nConexión realizada correctamente")
        print(f"Liga: {data.get('tier')}")
        print(f"Cola: {data.get('queue')}")
        print(f"Jugadores obtenidos: {len(data.get('entries', []))}")

        print("\nEjemplo de 5 jugadores:")

        for player in data.get("entries", [])[:5]:
            print(
                f"LP: {player.get('leaguePoints')} | "
                f"Victorias: {player.get('wins')} | "
                f"Derrotas: {player.get('losses')}"
            )

    elif response.status_code == 429:
        print("Se ha alcanzado el límite de peticiones.")

    elif response.status_code in (401, 403):
        print("Error de autenticación o permisos. Revisa tu API key.")

    else:
        print(f"Error: {response.text[:300]}")

except requests.exceptions.RequestException as e:
    print(f"Error de conexión: {e}")
