"""Download the real flights of ``benchmarks/data`` from Horizons, of the Jet Propulsion Laboratory.

Run it with ``uv run python tools/real_flights.py``. It takes some minutes.
"""

import json
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).parent.parent / "benchmarks" / "data"
# Name, number of the spacecraft, centre, first and last date, and minutes between the states.
FLIGHTS = [
    ("artemis_1", "-1023", "500@399", "2022-11-16 08:50", "2022-12-11 17:00", 10),
    ("artemis_2", "-1024", "500@399", "2026-04-02 02:00", "2026-04-10 23:40", 10),
    ("capstone", "-1176", "500@301", "2022-12-20 00:00", "2026-01-01 00:00", 120),
]


def ask(body: str, centre: str, start: str, stop: str, minutes: int) -> np.ndarray:
    query = {
        "format": "json",
        "COMMAND": f"'{body}'",
        "EPHEM_TYPE": "VECTORS",
        "CENTER": f"'{centre}'",
        "START_TIME": f"'{start}'",
        "STOP_TIME": f"'{stop}'",
        "STEP_SIZE": f"'{minutes}m'",
        "REF_PLANE": "FRAME",
        "OUT_UNITS": "KM-S",
        "VEC_TABLE": "2",
        "CSV_FORMAT": "YES",
        "OBJ_DATA": "NO",
    }
    address = "https://ssd.jpl.nasa.gov/api/horizons.api?" + urllib.parse.urlencode(query)
    request = urllib.request.Request(address, headers={"User-Agent": "threebodykit"})
    with urllib.request.urlopen(request, timeout=300) as answer:
        text = json.load(answer)["result"]
    if "$$SOE" not in text:
        raise RuntimeError(text)
    rows = text.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines()
    return np.array([[float(x) for x in row.split(",")[2:8]] for row in rows])


if __name__ == "__main__":
    for name, body, centre, start, stop, minutes in FLIGHTS:
        states = ask(body, centre, start, stop, minutes)
        file = FOLDER / f"{name}.npz"
        # Integers of 1 cm and 1 mm/s over a thousand are smaller when they are compressed.
        place, speed = np.rint(states[:, :3] * 1e5), np.rint(states[:, 3:] * 1e9)
        np.savez_compressed(
            file,
            start=np.datetime64(start.replace(" ", "T")),
            minutes=minutes,
            place=place.astype(np.int64),
            speed=speed.astype(np.int64),
        )
        print(name, len(states), "states", file.stat().st_size // 1000, "kB")
