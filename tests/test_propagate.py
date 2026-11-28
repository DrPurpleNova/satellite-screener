"""Tests for screener.propagate."""

import tracemalloc

import numpy as np
import pytest
from sgp4 import omm
from sgp4.api import Satrec, SatrecArray

from screener.propagate import propagate_chunks, time_grid

# Same real OMM record used in test_catalog.py (CALSPHERE 1).
VALID = {
    "OBJECT_NAME": "CALSPHERE 1",
    "OBJECT_ID": "1964-063C",
    "EPOCH": "2026-10-27T08:52:54.094656",
    "MEAN_MOTION": 13.7674424,
    "ECCENTRICITY": 0.00248526,
    "INCLINATION": 90.222,
    "RA_OF_ASC_NODE": 74.833,
    "ARG_OF_PERICENTER": 249.9094,
    "MEAN_ANOMALY": 141.5248,
    "EPHEMERIS_TYPE": 0,
    "CLASSIFICATION_TYPE": "U",
    "NORAD_CAT_ID": 900,
    "ELEMENT_SET_NO": 999,
    "REV_AT_EPOCH": 8961,
    "BSTAR": 0.00043964555,
    "MEAN_MOTION_DOT": 4.42e-06,
    "MEAN_MOTION_DDOT": 0,
}


def make(**changes):
    """Copy of VALID with some fields changed."""
    return {**VALID, **changes}


def satrec(rec):
    sat = Satrec()
    omm.initialize(sat, rec)
    return sat


_ref = satrec(VALID)
EPOCH_JD = _ref.jdsatepoch + _ref.jdsatepochF


def test_time_grid_includes_both_ends():
    jd0, fr = time_grid(EPOCH_JD, days=1, step_s=60)

    assert len(fr) == 1441
    assert jd0 + fr[0] == pytest.approx(EPOCH_JD, abs=1e-9)
    assert fr[-1] - fr[0] == pytest.approx(1.0, abs=1e-12)


def test_chunks_cover_the_grid_exactly_once():
    sats = SatrecArray([satrec(VALID)])
    chunks = list(propagate_chunks(sats, EPOCH_JD, days=1, chunk_steps=100))

    sizes = [c.r.shape[1] for c in chunks]
    assert sum(sizes) == 1441
    assert sizes[-1] == 41  # last chunk is shorter
    assert [c.start_index for c in chunks] == list(range(0, 1441, 100))


def test_matches_single_satellite_propagation():
    recs = [make(NORAD_CAT_ID=1), make(NORAD_CAT_ID=2, MEAN_ANOMALY=10.0)]
    singles = [satrec(r) for r in recs]
    chunks = list(propagate_chunks(SatrecArray(singles), EPOCH_JD,
                                   days=0.1, chunk_steps=50))

    jd0, fr = time_grid(EPOCH_JD, days=0.1)
    for chunk in chunks:
        for k in range(chunk.r.shape[1]):
            for i, sat in enumerate(singles):
                _, r, _ = sat.sgp4(jd0, fr[chunk.start_index + k])
                np.testing.assert_allclose(chunk.r[i, k], r, atol=1e-9)


def test_failed_points_are_nan():
    # Very low orbit (~16.3 rev/day, ~200 km) with high drag: SGP4 reports
    # decay (error 6) within the 7 days.
    sats = SatrecArray([satrec(make(MEAN_MOTION=16.3, BSTAR=0.01))])
    chunks = list(propagate_chunks(sats, EPOCH_JD, days=7, chunk_steps=1000))

    errors = np.concatenate([c.errors for c in chunks], axis=1)
    r = np.concatenate([c.r for c in chunks], axis=1)
    assert (errors != 0).any()
    assert np.isnan(r[errors != 0]).all()
    assert not np.isnan(r[errors == 0]).any()


def test_rejects_invalid_chunk_size():
    with pytest.raises(ValueError):
        next(propagate_chunks(SatrecArray([satrec(VALID)]), EPOCH_JD, chunk_steps=0))


def test_only_one_chunk_alive_at_a_time():
    # Regression test: the generator used to keep the previous chunk's arrays
    # alive while computing the next one, doubling the peak memory.
    n, steps = 2000, 100
    sats = SatrecArray([satrec(VALID)] * n)
    chunk_bytes = n * steps * 3 * 8 * 2  # positions + velocities, float64

    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        base, _ = tracemalloc.get_traced_memory()
        for chunk in propagate_chunks(sats, EPOCH_JD, days=0.5, chunk_steps=steps):
            del chunk
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak - base < 1.5 * chunk_bytes
