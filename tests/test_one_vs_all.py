"""Tests for screener.one_vs_all.

Levels 1-3 are tested on synthetic straight-line trajectories, where the
true closest approach is known exactly. Level 4 (Newton) and the whole
pipeline are tested with real SGP4 orbits, against a much finer time step.
"""

import json

import numpy as np
import pytest
from sgp4 import omm
from sgp4.api import Satrec

from screener.catalog import load_catalog
from screener.one_vs_all import (
    Stats,
    find_candidates,
    quadratic_min,
    refine,
    screen_target,
)
from screener.propagate import Chunk

STEP_S = 60.0


# ----------------------------------------------------------------------------
# Synthetic trajectories
# ----------------------------------------------------------------------------

def flyby(n_steps, tca_step, miss_km, speed_kms, step_s=STEP_S):
    """Positions (n_steps, 3) of an object moving in a straight line past the
    origin: closest approach miss_km at time tca_step (in steps, may be
    fractional), relative speed speed_kms."""
    t_s = (np.arange(n_steps) - tca_step) * step_s
    r = np.zeros((n_steps, 3))
    r[:, 0] = miss_km
    r[:, 1] = speed_kms * t_s
    return r


def make_chunks(r, chunk_steps):
    """Split positions (n, t, 3) into Chunks, like propagate_chunks does."""
    n, t, _ = r.shape
    chunks = []
    for i in range(0, t, chunk_steps):
        part = r[:, i:i + chunk_steps].copy()
        errors = np.isnan(part[..., 0]).astype(np.uint8)
        chunks.append(Chunk(start_index=i, jd=np.arange(i, i + part.shape[1], dtype=float),
                            r=part, errors=errors))
    return chunks


def scene(*others, n_steps=100):
    """Catalog positions (1 + len(others), n_steps, 3): object 0 is the
    target, sitting at the origin; the others are given as (n_steps, 3)."""
    return np.stack([np.zeros((n_steps, 3)), *others])


def candidates(r, threshold_km=10.0, chunk_steps=30, **kwargs):
    stats = Stats()
    objects, steps, companions = find_candidates(
        make_chunks(r, chunk_steps), 0, threshold_km, STEP_S, stats=stats, **kwargs)
    return objects.tolist(), steps.tolist(), companions.tolist(), stats


# ----------------------------------------------------------------------------
# Level 3: quadratic interpolation
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("tca", [-0.9, -0.3, 0.0, 0.25, 0.5, 0.99])
def test_quadratic_min_is_exact_for_straight_lines(tca):
    # On a straight line the parabola through 3 samples is the trajectory
    # itself, so the minimum must be found exactly.
    r = flyby(3, tca_step=1 + tca, miss_km=2.0, speed_kms=15.0)
    tau, miss = quadratic_min(r[[0]], r[[1]], r[[2]])

    assert tau[0] == pytest.approx(tca, abs=1e-9)
    assert miss[0] == pytest.approx(2.0, abs=1e-6)


def test_quadratic_min_stays_between_the_samples():
    # Still approaching at the last sample: the answer is clipped to tau = 1.
    r = flyby(3, tca_step=5.0, miss_km=2.0, speed_kms=1.0)
    tau, miss = quadratic_min(r[[0]], r[[1]], r[[2]])

    assert tau[0] == 1.0
    assert miss[0] == pytest.approx(np.linalg.norm(r[2]))


def test_quadratic_min_nan_in_nan_out():
    p = np.array([[1.0, 2.0, 3.0]])
    _, miss = quadratic_min(np.full((1, 3), np.nan), p, p + 1)

    assert np.isnan(miss[0])


# ----------------------------------------------------------------------------
# Levels 1-2: sampling, padding, chunk and window edges
# ----------------------------------------------------------------------------

def test_flyby_between_two_samples_is_found():
    # 2 km miss exactly halfway between samples at 15 km/s: the nearest
    # samples are 450 km away. Only the padded threshold can catch it.
    r = scene(flyby(100, tca_step=40.5, miss_km=2.0, speed_kms=15.0))
    sampled = np.linalg.norm(r[1], axis=1).min()
    objects, steps, _, _ = candidates(r)

    assert sampled > 400
    assert objects == [1]
    assert steps[0] in (40, 41)


def test_without_padding_the_same_flyby_is_missed():
    # The reason for the padding: with a speed bound that is too low, the
    # threshold stays near 10 km and the 450 km samples never pass it.
    r = scene(flyby(100, tca_step=40.5, miss_km=2.0, speed_kms=15.0))
    objects, _, _, _ = candidates(r, max_rel_speed_kms=0.1)

    assert objects == []


def test_far_flyby_is_dropped_by_interpolation():
    # 50 km miss: a local minimum under the padded threshold (level 2), but
    # the interpolation sees it is far above 10 km (level 3).
    r = scene(flyby(100, tca_step=40.5, miss_km=50.0, speed_kms=15.0))
    objects, _, _, stats = candidates(r)

    assert stats.minima == 1
    assert objects == []


@pytest.mark.parametrize("tca_step", [29.0, 29.4, 29.5, 29.6, 30.0, 30.5])
def test_minimum_on_a_chunk_boundary_is_found_once(tca_step):
    # Chunks of 30 steps: samples 29 and 30 sit on the two sides of the
    # boundary. Whatever the chunk size, the result must be the same.
    r = scene(flyby(100, tca_step=tca_step, miss_km=2.0, speed_kms=10.0))
    small = candidates(r, chunk_steps=30)
    single = candidates(r, chunk_steps=1000)
    tiny = candidates(r, chunk_steps=1)

    assert small[0] == [1]
    assert small[:2] == single[:2] == tiny[:2]


@pytest.mark.parametrize("tca_step", [-3.0, 0.0, 99.0, 102.0])
def test_minimum_at_the_window_edges_is_kept(tca_step):
    # Closest approach before the start or after the end of the window:
    # the nearest edge sample is the minimum inside the window.
    r = scene(flyby(100, tca_step=tca_step, miss_km=2.0, speed_kms=0.05))
    objects, steps, _, _ = candidates(r)

    assert objects == [1]
    assert steps == [0 if tca_step <= 0 else 99]


def test_target_and_failed_points_never_become_candidates():
    bad = flyby(100, tca_step=40.0, miss_km=1.0, speed_kms=5.0)
    bad[35:45] = np.nan  # SGP4 failed around the closest approach
    r = scene(bad)
    objects, _, companions, _ = candidates(r)

    assert objects == []
    assert companions == []


def test_several_objects_and_several_passes():
    # Object 1 passes twice, object 2 once, object 3 never comes close.
    twice = flyby(100, tca_step=20.2, miss_km=3.0, speed_kms=7.0)
    second = flyby(100, tca_step=70.7, miss_km=1.0, speed_kms=7.0)
    twice[50:] = second[50:]
    r = scene(twice,
              flyby(100, tca_step=55.0, miss_km=8.0, speed_kms=12.0),
              flyby(100, tca_step=10.0, miss_km=900.0, speed_kms=7.0))
    objects, steps, _, _ = candidates(r)

    assert sorted(zip(objects, steps)) == [(1, 20), (1, 71), (2, 55)]


def test_companion_is_reported_apart():
    # A docked object: always ~50 m from the target, with a small wobble
    # that creates many tiny local minima. It is not a close approach.
    wobble = np.zeros((100, 3))
    wobble[:, 0] = 0.05 + 0.001 * np.sin(np.arange(100))
    r = scene(wobble, flyby(100, tca_step=40.5, miss_km=2.0, speed_kms=15.0))
    objects, _, companions, stats = candidates(r)

    assert companions == [1]
    assert objects == [2]
    assert stats.companions == 1


# ----------------------------------------------------------------------------
# Level 4 and the whole pipeline, with real SGP4 orbits
# ----------------------------------------------------------------------------

# Same real OMM record used in the other tests (CALSPHERE 1, near-polar).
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
# Same orbit turned by 90 degrees around the polar axis: the two cross near
# the poles twice per orbit, ~31 km apart at ~10 km/s.
CROSSING = {**VALID, "OBJECT_NAME": "CROSSING", "NORAD_CAT_ID": 901,
            "RA_OF_ASC_NODE": VALID["RA_OF_ASC_NODE"] + 90, "MEAN_ANOMALY": 141.6248}


def satrec(rec):
    sat = Satrec()
    omm.initialize(sat, rec)
    return sat


def dense_minimum():
    """Brute force: one sample every 0.1 s over the first 2 hours.
    Returns (a, b, jd0, fr_min, d_min)."""
    a, b = satrec(VALID), satrec(CROSSING)
    jd0 = np.floor(a.jdsatepoch + a.jdsatepochF)
    fr0 = a.jdsatepoch + a.jdsatepochF - jd0
    fr = fr0 + np.arange(0, 7200, 0.1) / 86400
    _, ra, _ = a.sgp4_array(np.full_like(fr, jd0), fr)
    _, rb, _ = b.sgp4_array(np.full_like(fr, jd0), fr)
    d = np.linalg.norm(rb - ra, axis=1)
    k = int(np.argmin(d))
    return a, b, jd0, fr[k], d[k]


def test_refine_matches_dense_sampling():
    a, b, jd0, fr_min, d_min = dense_minimum()
    # Refine in a 2 minute bracket around the brute-force minimum.
    fr_tca, miss, speed = refine(a, b, jd0, fr_min - 60 / 86400, fr_min + 60 / 86400)

    assert miss <= d_min + 1e-9           # never worse than the samples
    assert miss == pytest.approx(d_min, abs=0.01)
    assert abs(fr_tca - fr_min) * 86400 < 0.1
    assert 5 < speed < 15


def test_refine_returns_the_edge_outside_the_minimum():
    a, b, jd0, fr_min, _ = dense_minimum()
    minute = 60 / 86400
    after = (fr_min + 0.2 * minute, fr_min + 1.2 * minute)    # receding
    before = (fr_min - 1.2 * minute, fr_min - 0.2 * minute)   # approaching

    assert refine(a, b, jd0, *after)[0] == after[0]
    assert refine(a, b, jd0, *before)[0] == before[1]


def bisection(a, b, jd0, lo, hi, steps=60):
    """Reference for refine: plain bisection on r . v (the stage 2 method)."""
    def g(fr):
        _, r1, v1 = b.sgp4(jd0, fr)
        _, r2, v2 = a.sgp4(jd0, fr)
        return np.dot(np.subtract(r1, r2), np.subtract(v1, v2))
    for _ in range(steps):
        mid = (lo + hi) / 2
        if g(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


class CountingSatrec:
    """Wraps a Satrec and counts its sgp4 calls."""

    def __init__(self, sat):
        self.sat, self.calls = sat, 0

    def sgp4(self, jd, fr):
        self.calls += 1
        return self.sat.sgp4(jd, fr)


@pytest.mark.parametrize("offset_s", [-50.0, -20.0, -3.0, 0.0, 7.0, 31.0, 55.0])
def test_newton_matches_bisection_and_is_fast(offset_s):
    # Brackets of 2 minutes placed anywhere around the true minimum (as the
    # samples k-1 and k+1 would be): Newton must land on the same TCA as a
    # 60-step bisection, with far fewer SGP4 calls.
    a, b, jd0, fr_min, _ = dense_minimum()
    minute = 60 / 86400
    centre = fr_min + offset_s / 86400
    lo, hi = centre - minute, centre + minute
    ca, cb = CountingSatrec(a), CountingSatrec(b)

    fr_tca, _, _ = refine(ca, cb, jd0, lo, hi)

    assert abs(fr_tca - bisection(a, b, jd0, lo, hi)) * 86400 < 1e-5
    assert ca.calls == cb.calls <= 9     # bisection to 1 us needs ~30


def test_newton_on_a_slow_pair():
    # Almost the same orbit, a fraction of a degree behind: relative speed
    # of a few m/s, where v . v is tiny and Newton is the least comfortable.
    slow = {**VALID, "NORAD_CAT_ID": 905, "MEAN_ANOMALY": VALID["MEAN_ANOMALY"] + 0.02,
            "RA_OF_ASC_NODE": VALID["RA_OF_ASC_NODE"] + 0.01}
    a, b = satrec(VALID), satrec(slow)
    jd0 = np.floor(a.jdsatepoch + a.jdsatepochF)
    fr = a.jdsatepoch + a.jdsatepochF - jd0 + np.arange(0, 7200, 1.0) / 86400
    _, ra, _ = a.sgp4_array(np.full_like(fr, jd0), fr)
    _, rb, _ = b.sgp4_array(np.full_like(fr, jd0), fr)
    d = np.linalg.norm(rb - ra, axis=1)
    k = int(np.argmin(d[1:-1])) + 1     # an inner minimum
    lo, hi = fr[max(k - 60, 0)], fr[min(k + 60, len(fr) - 1)]

    fr_tca, miss, speed = refine(a, b, jd0, lo, hi)

    assert speed < 0.1
    assert miss <= d[k] + 1e-9
    assert abs(fr_tca - bisection(a, b, jd0, lo, hi)) * 86400 < 1e-3


def write_catalog(tmp_path, records):
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


def test_coarse_step_finds_the_same_events_as_fine_step(tmp_path):
    # The real check of the whole funnel: a 60 s step must not lose any
    # event that a 5 s step (12x denser) finds.
    cat = load_catalog(write_catalog(tmp_path, [VALID, CROSSING]))
    start = cat.epochs_jd[0]

    coarse, _ = screen_target(cat, 0, 50.0, start, days=1, step_s=60)
    fine, _ = screen_target(cat, 0, 50.0, start, days=1, step_s=5, chunk_steps=720)

    assert len(coarse) == len(fine) > 20
    for c, f in zip(coarse, fine):
        assert c.norad_id == f.norad_id == 901
        assert abs(c.tca_jd - f.tca_jd) * 86400 < 0.01
        assert c.miss_km == pytest.approx(f.miss_km, abs=1e-6)
        assert c.rel_speed_kms == pytest.approx(f.rel_speed_kms, abs=1e-6)


def test_events_are_sorted_and_under_threshold(tmp_path):
    cat = load_catalog(write_catalog(tmp_path, [VALID, CROSSING]))
    events, companions = screen_target(cat, 0, 31.25, cat.epochs_jd[0], days=1)

    assert len(companions) == 0
    assert events, "expected some passes under 31.25 km"
    assert all(e.miss_km <= 31.25 for e in events)
    assert [e.tca_jd for e in events] == sorted(e.tca_jd for e in events)


def test_identical_object_is_a_companion(tmp_path):
    twin = {**VALID, "OBJECT_NAME": "TWIN", "NORAD_CAT_ID": 902}
    cat = load_catalog(write_catalog(tmp_path, [VALID, twin, CROSSING]))
    events, companions = screen_target(cat, 0, 50.0, cat.epochs_jd[0], days=0.5)

    assert companions.tolist() == [1]
    assert {e.norad_id for e in events} == {901}
