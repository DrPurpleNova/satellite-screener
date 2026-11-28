"""Tests for screener.catalog."""

import json
from datetime import datetime, timezone

import numpy as np
import pytest
from sgp4.api import SatrecArray, jday

from screener.catalog import load_catalog, now_jd, parse_utc

# A real OMM record from CelesTrak (CALSPHERE 1, epoch 2026-10-27).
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
    """Copy of VALID with some fields changed; a value of None removes the field."""
    rec = dict(VALID)
    for key, value in changes.items():
        if value is None:
            rec.pop(key)
        else:
            rec[key] = value
    return rec


def write_catalog(tmp_path, records):
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


def test_valid_record_is_loaded(tmp_path):
    cat = load_catalog(write_catalog(tmp_path, [VALID]))

    assert cat.n_read == 1
    assert len(cat) == 1
    assert cat.skipped == []
    assert isinstance(cat.sats, SatrecArray)
    assert cat.norad_ids.tolist() == [900]
    assert cat.names.tolist() == ["CALSPHERE 1"]

    expected_jd, expected_fr = jday(2026, 10, 27, 8, 52, 54.094656)
    assert cat.epochs_jd[0] == pytest.approx(expected_jd + expected_fr, abs=1e-8)


def test_arrays_stay_aligned_when_records_are_skipped(tmp_path):
    records = [
        make(OBJECT_NAME="A", NORAD_CAT_ID=1),
        make(OBJECT_NAME="BROKEN", MEAN_MOTION=None),
        make(OBJECT_NAME="C", NORAD_CAT_ID=3),
    ]
    cat = load_catalog(write_catalog(tmp_path, records))

    assert cat.n_read == 3
    assert len(cat) == 2
    assert cat.names.tolist() == ["A", "C"]
    assert cat.norad_ids.tolist() == [1, 3]
    assert len(cat.epochs_jd) == 2


@pytest.mark.parametrize("norad_id", [100_000, 101_520, 339_999, 340_000, 999_999])
def test_six_digit_norad_ids_are_kept(tmp_path, norad_id):
    # New objects have 6-digit ids; ids above 339999 do not fit sgp4's
    # Alpha-5 field, but they must still be loaded with the real id.
    cat = load_catalog(write_catalog(tmp_path, [make(NORAD_CAT_ID=norad_id)]))

    assert cat.skipped == []
    assert cat.norad_ids.tolist() == [norad_id]


def test_large_id_propagates_like_small_id(tmp_path):
    records = [make(NORAD_CAT_ID=900), make(NORAD_CAT_ID=999_999)]
    cat = load_catalog(write_catalog(tmp_path, records))

    jd = np.array([cat.epochs_jd[0]])
    e, r, v = cat.sats.sgp4(np.floor(jd), jd - np.floor(jd))
    assert (e == 0).all()
    np.testing.assert_array_equal(r[0], r[1])


def test_missing_field_is_skipped_with_key_error(tmp_path):
    cat = load_catalog(write_catalog(tmp_path, [make(MEAN_MOTION=None)]))

    assert len(cat) == 0
    assert len(cat.skipped) == 1
    name, reason = cat.skipped[0]
    assert name == "CALSPHERE 1"
    assert reason.startswith("KeyError")


def test_malformed_value_is_skipped_with_value_error(tmp_path):
    cat = load_catalog(write_catalog(tmp_path, [make(EPOCH="not a date")]))

    assert len(cat) == 0
    assert cat.skipped[0][1].startswith("ValueError")


def test_physically_invalid_orbit_is_skipped_by_sgp4(tmp_path):
    # Eccentricity must be < 1 for a closed orbit: SGP4 init rejects it.
    cat = load_catalog(write_catalog(tmp_path, [make(ECCENTRICITY=1.5)]))

    assert len(cat) == 0
    assert "sgp4 init error" in cat.skipped[0][1]


def test_empty_catalog(tmp_path):
    cat = load_catalog(write_catalog(tmp_path, []))

    assert cat.n_read == 0
    assert len(cat) == 0
    assert cat.skipped == []


def test_now_jd_matches_current_utc_time():
    t = datetime.now(timezone.utc)
    jd, fr = jday(t.year, t.month, t.day, t.hour, t.minute, t.second)
    one_minute = 1 / 1440
    assert now_jd() == pytest.approx(jd + fr, abs=one_minute)


def test_parse_utc_without_offset_is_utc():
    jd, fr = jday(2026, 11, 27, 13, 0, 0)
    assert parse_utc("2026-11-27T13:00") == pytest.approx(jd + fr, abs=1e-9)


def test_parse_utc_converts_other_offsets():
    # 14:00 in Zurich (UTC+1) is 13:00 UTC.
    assert parse_utc("2026-11-27T14:00+01:00") == pytest.approx(
        parse_utc("2026-11-27T13:00Z"), abs=1e-9)


def test_parse_utc_rejects_garbage():
    with pytest.raises(ValueError):
        parse_utc("yesterday")
