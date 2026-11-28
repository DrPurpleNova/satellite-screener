"""Tests for screener.explore.

The geometry (RIC frame) is tested on vectors built by hand. The export is
tested end to end: all_vs_all writes a CSV from a small real catalog, then
explore must reproduce its distances and refuse a catalog that does not
match.
"""

import csv
import json

import numpy as np
import pytest

from screener.all_vs_all import main as all_vs_all_main
from screener.catalog import load_catalog
from screener.explore import (
    Event,
    MismatchError,
    export,
    jd_to_iso,
    main,
    orbit_track,
    period_s,
    pick_tracked,
    positions,
    read_events,
    ric_matrix,
    same_fleet,
    split_utc,
)
from tests.test_all_vs_all import CROSSING, CROSSING_2, VALID, write_catalog


# ----------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------

# A circular orbit seen at one instant: on the x axis, moving along y.
R = np.array([7000.0, 0.0, 0.0])
V = np.array([0.0, 7.5, 0.0])


def test_ric_axes_for_a_simple_state():
    m = ric_matrix(R, V)

    assert m @ np.array([1.0, 0, 0]) == pytest.approx([1, 0, 0])  # up = radial
    assert m @ np.array([0, 1.0, 0]) == pytest.approx([0, 1, 0])  # along v = in-track
    assert m @ np.array([0, 0, 1.0]) == pytest.approx([0, 0, 1])  # normal = cross-track


@pytest.mark.parametrize("seed", range(5))
def test_ric_is_a_rotation(seed):
    rng = np.random.default_rng(seed)
    r = rng.normal(size=3) * 7000
    v = np.cross(r, rng.normal(size=3))  # any velocity not parallel to r
    m = ric_matrix(r, v)

    assert m @ m.T == pytest.approx(np.eye(3))  # orthonormal rows
    assert np.linalg.det(m) == pytest.approx(1.0)  # right-handed, no mirror
    d = rng.normal(size=3)
    assert np.linalg.norm(m @ d) == pytest.approx(np.linalg.norm(d))  # lengths kept


def test_ric_in_track_follows_the_velocity_on_an_eccentric_orbit():
    # Velocity not perpendicular to r (eccentric orbit): in-track is the
    # part of v perpendicular to r, so v has no cross-track component.
    v = np.array([1.0, 7.0, 0.0])
    ric_v = ric_matrix(R, v) @ v

    assert ric_v[0] == pytest.approx(1.0)
    assert ric_v[1] == pytest.approx(7.0)
    assert ric_v[2] == pytest.approx(0.0)


# ----------------------------------------------------------------------------
# Reading and selecting events
# ----------------------------------------------------------------------------

def write_events(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["tca_utc", "norad_a", "name_a", "norad_b", "name_b",
                    "miss_km", "rel_speed_kms"])
        w.writerows(rows)


def test_read_events_filters_by_distance_and_counts_all(tmp_path):
    path = tmp_path / "events.csv"
    write_events(path, [
        ["2026-11-28T10:00:00.000+00:00", 1, "A", 2, "B", "0.5000", "10.0"],
        ["2026-11-28T09:00:00.000+00:00", 1, "A", 3, "C", "3.0000", "10.0"],
        ["2026-11-28T08:00:00.000+00:00", 2, "B", 3, "C", "1.0000", "10.0"],  # not < 1
    ])
    events, total = read_events(path, 1.0)

    assert total == 3
    assert [(e.norad_a, e.norad_b) for e in events] == [(1, 2)]


def test_split_utc_keeps_the_fraction_separate():
    jd, fr = split_utc("2026-11-28T12:00:00.000+00:00")

    # Noon is half a day after the Julian day that starts at midnight.
    assert (jd, fr) == (2461372.5, 0.5)


def test_jd_to_iso_round_trip():
    text = "2026-11-28T11:14:54.547Z"

    assert jd_to_iso(*split_utc(text)) == text


@pytest.mark.parametrize("a, b, expected", [
    ("STARLINK-3786", "STARLINK-34689", True),
    ("ONEWEB-0012", "ONEWEB-0345", True),
    ("ISS (ZARYA)", "ISS (NAUKA)", True),
    ("STARLINK-3786", "ONEWEB-0012", False),
    ("IRIDE-MS1-EAGLET 2-18", "NUSAT-64 (GLADYS WEST)", False),
    ("", "", False),
])
def test_same_fleet(a, b, expected):
    assert same_fleet(a, b) is expected


def ev(fr, miss, name_a="A", name_b="B"):
    return Event("", 2461000.5, fr, 1, name_a, 2, name_b, miss, 1.0)


def test_pick_tracked_takes_the_closest_in_time_order():
    events = [ev(0.1, 0.9), ev(0.2, 0.1), ev(0.3, 0.5), ev(0.4, 0.3)]

    assert pick_tracked(events, 2) == [1, 3]
    assert pick_tracked(events, 10) == [0, 1, 2, 3]


def test_pick_tracked_limits_same_fleet_pairs():
    fleet = [ev(0.01 * i, 0.001 * i, "STARLINK-1", "STARLINK-2") for i in range(10)]
    others = [ev(0.5 + 0.01 * i, 0.5 + 0.001 * i) for i in range(10)]
    chosen = pick_tracked(fleet + others, 10, fleet_share=0.2)

    assert len(chosen) == 10
    assert chosen[:2] == [0, 1]               # the 2 closest fleet pairs...
    assert all(i >= 10 for i in chosen[2:])   # ...then only other pairs


# ----------------------------------------------------------------------------
# Export with real SGP4 orbits
# ----------------------------------------------------------------------------

@pytest.fixture
def screened(tmp_path):
    """A small catalog and the events all_vs_all finds in it."""
    catalog = write_catalog(tmp_path, [VALID, CROSSING, CROSSING_2])
    events_csv = tmp_path / "events.csv"
    all_vs_all_main(["--km", "50", "--start", "2026-11-27T13:00", "--days", "0.5",
                     "--catalog", str(catalog), "--csv", str(events_csv)])
    return catalog, events_csv


def test_track_spans_one_orbit_centred_on_the_tca(screened):
    catalog, events_csv = screened
    cat = load_catalog(catalog)
    e = read_events(events_csv, 50.0)[0][0]
    sat = cat.satrecs[0]
    track = orbit_track(sat, e.jd, e.fr, 97)

    assert track.shape == (97, 3)
    assert track[48] == pytest.approx(positions(sat, e.jd, [e.fr])[0][0])
    # One period later the object is back almost where it started.
    assert np.linalg.norm(track[-1] - track[0]) < 100
    assert period_s(sat) == pytest.approx(86400 / VALID["MEAN_MOTION"], rel=1e-3)


def test_export_reproduces_the_csv_distances(screened):
    catalog, events_csv = screened
    cat = load_catalog(catalog)
    events, total = read_events(events_csv, 50.0)
    index, tracks = export(cat, events, total, 50.0, n_points=21)
    rows = [dict(zip(index["columns"], r)) for r in index["rows"]]

    assert len(rows) == len(events) == total > 0
    assert len(tracks["tracks"]) == len(rows)  # fewer than max_tracks: all of them
    assert [r["t"] for r in rows] == sorted(r["t"] for r in rows)
    assert set(index["names"]) == {"900", "901", "902"}
    for r in rows:
        tr = tracks["tracks"][r["track"]]
        # Middle of the fly-by = TCA: B is miss km away from A, and that is
        # the smallest distance of the whole fly-by.
        dist = np.array(tr["dist"])
        mid = len(dist) // 2
        assert dist[mid] == pytest.approx(r["miss"], abs=1e-3)
        assert dist.argmin() == mid
        assert np.linalg.norm(tr["ric"]) == pytest.approx(r["miss"], abs=1e-3)
        # The middle points of the two orbits are miss km apart too.
        ta, tb = np.array(tr["ta"]), np.array(tr["tb"])
        assert ta.shape == tb.shape == (21, 3)
        assert np.linalg.norm(tb[10] - ta[10]) == pytest.approx(r["miss"], abs=0.2)


def test_export_times_are_seconds_from_t0(screened):
    catalog, events_csv = screened
    cat = load_catalog(catalog)
    events, total = read_events(events_csv, 50.0)
    index, _ = export(cat, events, total, 50.0, n_points=3)
    first = min(events, key=lambda e: (e.jd, e.fr))

    t0_jd, t0_fr = split_utc(index["t0"])
    assert index["t0"].endswith(":00:00.000Z")  # a whole hour
    assert index["rows"][0][0] == pytest.approx(
        ((first.jd - t0_jd) + (first.fr - t0_fr)) * 86400, abs=1e-3)


def test_export_without_tracks(screened):
    catalog, events_csv = screened
    cat = load_catalog(catalog)
    events, total = read_events(events_csv, 50.0)
    index, tracks = export(cat, events, total, 50.0, max_tracks=0)

    assert tracks["tracks"] == []
    assert all(r[-1] == -1 for r in index["rows"])


def test_export_rejects_a_wrong_distance(screened):
    catalog, events_csv = screened
    cat = load_catalog(catalog)
    events, total = read_events(events_csv, 50.0)
    events[0].miss_km += 0.5

    with pytest.raises(MismatchError, match="different catalog"):
        export(cat, events, total, 50.0)


def test_main_refuses_a_catalog_from_another_download(screened, tmp_path, capsys):
    # Same objects, but one has newer elements: positions move by many km.
    _, events_csv = screened
    newer = {**CROSSING, "MEAN_ANOMALY": CROSSING["MEAN_ANOMALY"] + 1}
    other = tmp_path / "other"
    other.mkdir()
    catalog = write_catalog(other, [VALID, newer, CROSSING_2])
    out = tmp_path / "out"

    assert main(["--catalog", str(catalog), "--events", str(events_csv),
                 "--km", "50", "--out-dir", str(out)]) == 1
    assert "different catalog" in capsys.readouterr().out
    assert not out.exists()


def test_main_rejects_an_object_missing_from_the_catalog(screened, tmp_path, capsys):
    _, events_csv = screened
    other = tmp_path / "other"
    other.mkdir()
    catalog = write_catalog(other, [VALID, CROSSING])  # CROSSING_2 is gone

    assert main(["--catalog", str(catalog), "--events", str(events_csv),
                 "--km", "50", "--out-dir", str(tmp_path / "out")]) == 1
    assert "not in the catalog" in capsys.readouterr().out


def test_main_writes_the_json(screened, tmp_path):
    catalog, events_csv = screened
    out = tmp_path / "docs" / "data"

    assert main(["--catalog", str(catalog), "--events", str(events_csv),
                 "--km", "20", "--max-tracks", "3", "--out-dir", str(out)]) == 0
    index = json.loads((out / "events.json").read_text(encoding="utf-8"))
    tracks = json.loads((out / "tracks.json").read_text(encoding="utf-8"))
    with open(events_csv, encoding="utf-8") as f:
        misses = [float(r["miss_km"]) for r in csv.DictReader(f)]

    assert index["total_events"] == len(misses)
    assert index["threshold_km"] == 20
    assert "CelesTrak" in index["source"]
    assert len(index["rows"]) == sum(m < 20 for m in misses) > 3
    assert len(tracks["tracks"]) == 3
    # The 3D view goes to the closest events, but "CROSSING" and
    # "CROSSING 2" count as one fleet: with 3 tracks, 20% = 0 fleet pairs.
    tracked = [r for r in index["rows"] if r[-1] >= 0]
    others = [r for r in index["rows"] if r[-1] < 0 and not r[5]]
    assert not any(r[5] for r in tracked)
    assert max(r[3] for r in tracked) <= min(r[3] for r in others)


@pytest.mark.parametrize("points", ["2", "1"])
def test_main_needs_an_odd_number_of_points(points):
    with pytest.raises(SystemExit):
        main(["--points", points])
