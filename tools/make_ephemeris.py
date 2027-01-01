"""Fit the positions of the Moon and the Sun, and save them in the package.

It reads the ephemeris DE440 of the Jet Propulsion Laboratory (R. S. Park et al., Astron. J. 161,
105, 2021), https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440s.bsp:

    uv run --with jplephem python tools/make_ephemeris.py de440s.bsp
"""

import sys
from pathlib import Path

import numpy as np
from jplephem.spk import SPK

TARGET = Path(__file__).parents[1] / "src" / "threebodykit" / "_ephemeris.npz"
FIRST, LAST = -1827.5, 18263.5  # days from 2000-01-01 12:00: from 1995 to 2050
EPOCH = 2451545.0
# Body, centre, days of each polynomial, number of its coefficients and last digit in km. In the
# numbers of the kernel, 3 is the centre of mass of the Earth and the Moon.
SERIES = {
    "moon": ((3, 301), (3, 399), 8, 14, 2e-4),
    "sun": ((0, 10), (0, 3), 32, 10, 0.1),
}


def main(path):
    """Fit each body, save the result and print its error."""
    kernel, result = SPK.open(path), {}
    for name, (body, centre, span, count, digit) in SERIES.items():

        def position(days, body=body, centre=centre):
            return kernel[body].compute(EPOCH + days) - kernel[centre].compute(EPOCH + days)

        starts = FIRST + span * np.arange(np.ceil((LAST - FIRST) / span))
        angles = np.pi * (np.arange(count) + 0.5) / count
        days = starts[:, None] + span * (np.cos(angles) + 1) / 2
        values = position(days.ravel()).reshape(3, *days.shape)
        waves = np.cos(np.arange(count)[:, None] * angles) * 2 / count
        waves[0] /= 2
        whole = np.rint(np.einsum("xsk,nk->snx", values, waves) / digit)
        assert np.abs(whole).max() < 2**31
        result[name] = whole.astype(np.int32)

        random = np.random.default_rng(1).uniform(FIRST, LAST, 20000)
        part = (random - FIRST) / span
        row = part.astype(int)
        x = 2 * (part - row) - 1
        series = np.cos(np.arange(count)[:, None] * np.arccos(x))
        found = digit * np.einsum("knx,nk->xk", whole[row], series)
        error = np.abs(found - position(random)).max()
        print(f"{name:8} {whole.size:7} numbers, largest error {1e3 * error:.1f} m")
    np.savez_compressed(TARGET, **result)
    print(f"{TARGET.name}: {TARGET.stat().st_size / 1024:.0f} kB")


if __name__ == "__main__":
    main(sys.argv[1])
