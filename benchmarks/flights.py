"""Read the real flights of the folder ``data``."""

from pathlib import Path

import numpy as np

# The dates of the files are in the time of the ephemeris, which is ahead of UTC since 2017.
AHEAD = np.timedelta64(69184, "ms")


def read(name):
    """Dates in UTC, and states in km and km/s."""
    with np.load(Path(__file__).parent / "data" / f"{name}.npz") as data:
        states = np.concatenate([data["place"] / 1e5, data["speed"] / 1e9], axis=1)
        minutes = np.arange(len(states)) * np.timedelta64(int(data["minutes"]), "m")
        return data["start"].astype("datetime64[ms]") + minutes - AHEAD, states
