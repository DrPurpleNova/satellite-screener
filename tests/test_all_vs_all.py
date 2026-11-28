"""Tests for screener.all_vs_all.

The grid is tested against brute force on random points. Levels 1-3 are
tested on synthetic straight-line trajectories, as in test_one_vs_all.
The whole pipeline is tested with real SGP4 orbits against one_vs_all,
which is the brute force we already trust.
"""

import csv
import json
from datetime import datetime, timedelta

import numpy as np
import pytest
from sgp4 import omm
from sgp4.api import Satrec

from screener.all_vs_all import (
    Stats,
    close_pairs,
    companions_path,
    find_pair_candidates,
    main,
    screen_all,
)
from screener.catalog import load_catalog
from screener.one_vs_all import screen_target
from screener.propagate import Chunk

STEP_S = 60.0


# ----------------------------------------------------------------------------
# The grid
# ----------------------------------------------------------------------------

def brute_pairs(x, cell_km):
    """Every pair closer than cell_km, the slow and obvious way."""
    d = np.linalg.norm(x[:, None] - x[None], axis=2)  # NaN rows: never < cell
    i, j = np.nonzero(np.triu(d < cell_km, k=1))
    return sorted(zip(i.tolist(), j.tolist()))


def grid_pairs(x, cell_km):
    i, j, d = close_pairs(x, cell_km)
    assert np.all(i < j)
    assert np.all(d < cell_km)
    return sorted(zip(i.tolist(), j.tolist()))


@pytest.mark.parametrize("seed", range(20))
def test_grid_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 400))
    cell = float(rng.uniform(1, 50))
    x = rng.uniform(-300, 300, (n, 3))  # negative coordinates too

    assert grid_pairs(x, cell) == brute_pairs(x, cell)


def test_grid_with_points_on_cell_borders():
    # Coordinates that are exact multiples of the cell size sit on the
    # border between two cells: floor() must still put close points in
    # neighbouring cells.
    cell = 10.0
    x = np.array([[0.0, 0.0, 0.0], [-0.0, 9.999, 0.0], [10.0, 10.0, 10.0],
                  [-10.0, -10.0, -10.0], [-19.99, -10.0, -10.0], [20.0, 0.0, 0.0]])

    assert grid_pairs(x, cell) == brute_pairs(x, cell)


def test_grid_distance_is_strictly_below_the_cell():
    x = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 9.999999, 0.0]])

    assert grid_pairs(x, 10.0) == [(0, 2)]


def test_grid_ignores_nan_points():
    x = np.array([[0.0, 0.0, 0.0], [np.nan, 0.0, 0.0], [1.0, 0.0, 0.0], [np.nan] * 3])

    assert grid_pairs(x, 10.0) == [(0, 2)]


def test_grid_many_points_in_one_cell():
    # A crowded cell (a cluster of docked objects): every pair once.
    x = np.random.default_rng(0).uniform(0, 1, (50, 3))

    assert len(grid_pairs(x, 10.0)) == 50 * 49 // 2


@pytest.mark.parametrize("n", [0, 1])
def test_grid_with_too_few_points(n):
    i, j, d = close_pairs(np.zeros((n, 3)), 10.0)

    assert len(i) == len(j) == len(d) == 0


def test_grid_rejects_cells_too_small_for_the_coordinates():
    x = np.array([[0.0, 0.0, 0.0], [1e9, 0.0, 0.0]])

    with pytest.raises(ValueError):
        close_pairs(x, 1.0)


# ----------------------------------------------------------------------------
# Levels 1-3 on synthetic trajectories
# ----------------------------------------------------------------------------

def line(n_steps, start, velocity, step_s=STEP_S):
    """Positions (n_steps, 3) of an object moving in a straight line."""
    t_s = np.arange(n_steps)[:, None] * step_s
    return np.asarray(start, float) + np.asarray(velocity, float) * t_s


def crossing(n_steps, tca_step, miss_km, speed_kms, origin=(0.0, 0.0, 0.0)):
    """Two objects that pass each other at time tca_step (in steps, may be
    fractional), miss_km apart, at relative speed speed_kms. Both move."""
    origin = np.asarray(origin, float)
    t0 = tca_step * STEP_S
    v = speed_kms / 2
    a = line(n_steps, origin + [0, v * t0, 0], [0, -v, 0])
    b = line(n_steps, origin + [miss_km, -v * t0, 0], [0, v, 0])
    return a, b


def make_chunks(r, chunk_steps):
    """Split positions (n, t, 3) into Chunks, like propagate_chunks does."""
    t = r.shape[1]
    chunks = []
    for i in range(0, t, chunk_steps):
        part = r[:, i:i + chunk_steps].copy()
        errors = np.isnan(part[..., 0]).astype(np.uint8)
        chunks.append(Chunk(start_index=i, jd=np.arange(i, i + part.shape[1], dtype=float),
                            r=part, errors=errors))
    return chunks


def candidates(r, threshold_km=10.0, chunk_steps=30, **kwargs):
    stats = Stats()
    a, b, steps, companions = find_pair_candidates(
        make_chunks(r, chunk_steps), r.shape[0], threshold_km, STEP_S, stats=stats, **kwargs)
    found = sorted(zip(a.tolist(), b.tolist(), steps.tolist()))
    return found, companions.tolist(), stats


def test_crossing_between_two_samples_is_found():
    # 2 km miss halfway between samples at 15 km/s: at the nearest samples
    # the two objects are 450 km apart. Only the padded cell catches it.
    a, b = crossing(100, tca_step=40.5, miss_km=2.0, speed_kms=15.0)
    far = line(100, [5000, 0, 0], [0, 7, 0])
    found, _, stats = candidates(np.stack([far, a, b]))

    assert np.linalg.norm(a - b, axis=1).min() > 400
    assert [(i, j) for i, j, _ in found] == [(1, 2)]
    assert found[0][2] in (40, 41)
    assert stats.steps == 100


def test_without_padding_the_same_crossing_is_missed():
    a, b = crossing(100, tca_step=40.5, miss_km=2.0, speed_kms=15.0)
    found, _, _ = candidates(np.stack([a, b]), max_rel_speed_kms=0.1)

    assert found == []


def test_far_crossing_is_dropped_by_interpolation():
    a, b = crossing(100, tca_step=40.5, miss_km=50.0, speed_kms=15.0)
    found, _, stats = candidates(np.stack([a, b]))

    assert stats.minima == 1
    assert found == []


@pytest.mark.parametrize("tca_step", [29.0, 29.4, 29.5, 29.6, 30.0, 30.5])
def test_minimum_on_a_chunk_boundary_is_found_once(tca_step):
    a, b = crossing(100, tca_step=tca_step, miss_km=2.0, speed_kms=10.0)
    r = np.stack([a, b])
    small = candidates(r, chunk_steps=30)[0]
    single = candidates(r, chunk_steps=1000)[0]
    tiny = candidates(r, chunk_steps=1)[0]

    assert len(small) == 1
    assert small == single == tiny


@pytest.mark.parametrize("tca_step", [-3.0, 0.0, 99.0, 102.0])
def test_minimum_at_the_window_edges_is_kept(tca_step):
    a, b = crossing(100, tca_step=tca_step, miss_km=2.0, speed_kms=0.05)
    found, _, _ = candidates(np.stack([a, b]))

    assert found == [(0, 1, 0 if tca_step <= 0 else 99)]


def test_failed_points_never_become_candidates():
    a, b = crossing(100, tca_step=40.0, miss_km=1.0, speed_kms=5.0)
    b[35:45] = np.nan  # SGP4 failed around the closest approach
    found, companions, _ = candidates(np.stack([a, b]))

    assert found == []
    assert companions == []


def test_several_pairs_in_different_places():
    # Two crossings far apart in space and time, plus a bystander.
    a, b = crossing(100, tca_step=20.2, miss_km=3.0, speed_kms=7.0, origin=(7000, 0, 0))
    c, d = crossing(100, tca_step=70.7, miss_km=1.0, speed_kms=12.0, origin=(-7000, 0, 0))
    bystander = line(100, [0, 0, 42000], [3, 0, 0])
    found, _, _ = candidates(np.stack([a, c, bystander, b, d]))

    assert found == [(0, 3, 20), (1, 4, 71)]


def test_companion_pair_is_reported_apart():
    # A docked pair: always ~50 m apart, with a wobble that creates many
    # tiny local minima. Not a close approach.
    a, b = crossing(100, tca_step=40.5, miss_km=2.0, speed_kms=15.0)
    docked = a.copy()
    docked[:, 0] += 0.05 + 0.001 * np.sin(np.arange(100))
    found, companions, stats = candidates(np.stack([a, docked, b]))

    assert companions == [[0, 1]]
    assert stats.companions == 1
    # Both members of the docked pair meet the third object.
    assert [(i, j) for i, j, _ in found] == [(0, 2), (1, 2)]


def test_pair_close_most_of_the_time_is_not_a_companion():
    a = line(100, [0, 0, 0], [7, 0, 0])
    b = a.copy()
    b[:, 1] = 1.0
    b[90:, 1] = 50.0  # drifts away at the end: not always within 10 km
    _, companions, _ = candidates(np.stack([a, b]))

    assert companions == []


# ----------------------------------------------------------------------------
# The whole pipeline with real SGP4 orbits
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
# The same orbit turned around the polar axis: they cross near the poles.
CROSSING = {**VALID, "OBJECT_NAME": "CROSSING", "NORAD_CAT_ID": 901,
            "RA_OF_ASC_NODE": VALID["RA_OF_ASC_NODE"] + 90, "MEAN_ANOMALY": 141.6248}
CROSSING_2 = {**VALID, "OBJECT_NAME": "CROSSING 2", "NORAD_CAT_ID": 902,
              "RA_OF_ASC_NODE": VALID["RA_OF_ASC_NODE"] + 45, "MEAN_ANOMALY": 141.5748}
TWIN = {**VALID, "OBJECT_NAME": "TWIN", "NORAD_CAT_ID": 903}


def write_catalog(tmp_path, records):
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


def test_same_events_as_one_vs_all(tmp_path):
    # one_vs_all run from every object is a brute force over all pairs:
    # all_vs_all must find exactly the same events (with a different step).
    cat = load_catalog(write_catalog(tmp_path, [VALID, CROSSING, CROSSING_2]))
    start = cat.epochs_jd[0]
    events, companions = screen_all(cat, 50.0, start, days=1, step_s=20)

    expected = []
    for i in range(len(cat)):
        for e in screen_target(cat, i, 50.0, start, days=1, step_s=60)[0]:
            if i < e.index:
                expected.append((i, e.index, e.tca_jd, e.miss_km))
    expected.sort(key=lambda x: x[2])

    assert len(companions) == 0
    assert len(events) == len(expected) > 20
    assert {(e.index_a, e.index_b) for e in events} == {(0, 1), (0, 2), (1, 2)}
    for e, (a, b, tca, miss) in zip(events, expected):
        assert (e.index_a, e.index_b) == (a, b)
        assert abs(e.tca_jd - tca) * 86400 < 0.01
        assert e.miss_km == pytest.approx(miss, abs=1e-6)


def test_identical_objects_are_a_companion_pair(tmp_path):
    cat = load_catalog(write_catalog(tmp_path, [VALID, TWIN, CROSSING]))
    events, companions = screen_all(cat, 50.0, cat.epochs_jd[0], days=0.5)

    assert companions.tolist() == [[0, 1]]
    assert {(e.index_a, e.index_b) for e in events} == {(0, 2), (1, 2)}


def test_events_are_sorted_and_under_threshold(tmp_path):
    cat = load_catalog(write_catalog(tmp_path, [VALID, CROSSING, CROSSING_2]))
    stats = Stats()
    events, _ = screen_all(cat, 31.25, cat.epochs_jd[0], days=1, stats=stats)

    assert events
    assert stats.events == len(events)
    assert all(e.miss_km <= 31.25 for e in events)
    assert [e.tca_jd for e in events] == sorted(e.tca_jd for e in events)


def test_main_with_fixed_start(tmp_path, capsys):
    # --start fixes the window (used to compare with SOCRATES): every event
    # in the CSV must fall inside it, whatever the current time is.
    catalog = write_catalog(tmp_path, [VALID, CROSSING])
    out = tmp_path / "events.csv"
    main(["--km", "50", "--start", "2026-11-27T13:00", "--days", "0.5",
          "--catalog", str(catalog), "--csv", str(out)])

    with open(out, encoding="utf-8") as f:
        tcas = [datetime.fromisoformat(r["tca_utc"]) for r in csv.DictReader(f)]
    start = datetime.fromisoformat("2026-11-27T13:00+00:00")
    assert tcas
    assert all(start <= t <= start + timedelta(days=0.5) for t in tcas)
    assert "Window: 2026-11-27 13:00:00 UTC" in capsys.readouterr().out


def test_main_saves_companions_next_to_the_events(tmp_path):
    catalog = write_catalog(tmp_path, [VALID, TWIN, CROSSING])
    out = tmp_path / "events.csv"
    main(["--km", "50", "--start", "2026-11-27T13:00", "--days", "0.25",
          "--catalog", str(catalog), "--csv", str(out)])

    assert companions_path(out) == tmp_path / "events_companions.csv"
    with open(companions_path(out), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows == [{"norad_a": "900", "name_a": "CALSPHERE 1",
                     "norad_b": "903", "name_b": "TWIN"}]
