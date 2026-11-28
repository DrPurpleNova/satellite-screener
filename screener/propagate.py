"""Propagate a whole catalog with vectorized SGP4, one time chunk at a time."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from sgp4.api import SatrecArray

SECONDS_PER_DAY = 86400.0


@dataclass
class Chunk:
    """Positions of every satellite over a contiguous block of time steps."""

    start_index: int   # index of the first step in the full time grid
    jd: np.ndarray     # float64, shape (t,), Julian date of each step
    r: np.ndarray      # float64, shape (n, t, 3), TEME position in km (NaN on error)
    errors: np.ndarray # uint8, shape (n, t), SGP4 error code (0 = ok)


def time_grid(start_jd: float, days: float = 7.0, step_s: float = 60.0) -> tuple[float, np.ndarray]:
    """Return (jd0, fr): a fixed whole Julian day plus growing day fractions.

    Keeping the large integer part separate from the small fraction avoids
    losing float64 precision when adding many small time steps.
    """
    jd0 = float(np.floor(start_jd))
    fr0 = start_jd - jd0
    n_steps = int(round(days * SECONDS_PER_DAY / step_s)) + 1  # include both ends
    fr = fr0 + np.arange(n_steps) * (step_s / SECONDS_PER_DAY)
    return jd0, fr


def propagate_chunks(
    sats: SatrecArray,
    start_jd: float,
    days: float = 7.0,
    step_s: float = 60.0,
    chunk_steps: int = 360,
) -> Iterator[Chunk]:
    """Yield positions for all satellites, `chunk_steps` time steps at a time.

    Memory per chunk is about n * chunk_steps * 3 * 8 bytes for r, plus the
    same again for the velocities SGP4 computes and we discard. Only one
    chunk is alive at a time, as long as the caller drops its reference too.
    """
    if chunk_steps < 1:
        raise ValueError("chunk_steps must be >= 1")
    jd0, fr = time_grid(start_jd, days, step_s)

    for i in range(0, len(fr), chunk_steps):
        fr_chunk = fr[i:i + chunk_steps]
        jd_chunk = np.full_like(fr_chunk, jd0)
        errors, r, _v = sats.sgp4(jd_chunk, fr_chunk)
        r[errors != 0] = np.nan  # failed points must never look like real positions
        yield Chunk(start_index=i, jd=jd_chunk + fr_chunk, r=r, errors=errors)
        # Drop our references before computing the next chunk: otherwise the
        # old arrays stay alive in this generator's frame until they are
        # reassigned, i.e. after sgp4 has built the new ones (2 chunks in RAM).
        del r, _v, errors
