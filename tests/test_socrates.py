"""Tests for screener.socrates.

All inputs are small files written by the tests: no network, no real data.
"""

import numpy as np
import pytest

from screener.all_vs_all import PairEvent, write_csv
from screener.catalog import parse_utc
from screener.socrates import (
    Events,
    Lookup,
    compare,
    constellation,
    in_window,
    jd_to_ms,
    load_companions,
    load_ours,
    load_socrates,
    load_status,
    match,
    report,
    same_elements,
    split_status,
)

HEADER = ("NORAD_CAT_ID_1,OBJECT_NAME_1,DSE_1,NORAD_CAT_ID_2,OBJECT_NAME_2,DSE_2,"
          "TCA,TCA_RANGE,TCA_RELATIVE_SPEED,MAX_PROB,DILUTION\n")


def write_socrates(tmp_path, rows):
    path = tmp_path / "socrates.csv"
    # SOCRATES files start with a byte order mark: check we survive it.
    path.write_text("﻿" + HEADER + "".join(r + "\n" for r in rows), encoding="utf-8")
    return path


def events(pairs_times, miss=1.0):
    """Events from (id_lo, id_hi, "2026-11-28T10:00:00") tuples."""
    n = len(pairs_times)
    return Events(
        id_lo=np.array([p[0] for p in pairs_times], np.int64),
        id_hi=np.array([p[1] for p in pairs_times], np.int64),
        name_lo=np.array(["A"] * n), name_hi=np.array(["B"] * n),
        tca=np.array([p[2] for p in pairs_times], dtype="datetime64[ms]"),
        miss_km=np.full(n, miss), speed_kms=np.full(n, 10.0))


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ("STARLINK-31037 [+]", ("STARLINK-31037", "+")),
    ("SL-24 R/B [-]", ("SL-24 R/B", "-")),
    ("OBJECT D [?]", ("OBJECT D", "?")),
    ("NO STATUS", ("NO STATUS", "")),
])
def test_split_status(raw, expected):
    assert split_status(raw) == expected


def test_load_socrates_orders_pairs_and_computes_epochs(tmp_path):
    path = write_socrates(tmp_path, [
        "100306,STARLINK-38147 [+],5.730,61230,OBJECT D [+],5.522,"
        "2026-12-02 19:29:39.633,0.004,14.449,1.000E+00,0.000",
        "58536,STARLINK-31037 [+],0.500,100279,STARLINK-37699 [P],1.000,"
        "2026-11-30 12:00:00.000,4.990,2.531,1.000E+00,0.000",
    ])
    soc = load_socrates(path)

    assert len(soc) == 2
    # First row had the bigger id first: it is swapped, with its name and DSE.
    assert soc.id_lo.tolist() == [61230, 58536]
    assert soc.id_hi.tolist() == [100306, 100279]
    assert soc.name_lo.tolist() == ["OBJECT D", "STARLINK-31037"]
    assert soc.name_hi.tolist() == ["STARLINK-38147", "STARLINK-37699"]
    assert soc.tca[0] == np.datetime64("2026-12-02T19:29:39.633")
    assert soc.miss_km.tolist() == [0.004, 4.990]
    # epoch = TCA - DSE
    assert soc.epoch_lo[1] == np.datetime64("2026-11-30T00:00:00.000")
    assert soc.epoch_hi[1] == np.datetime64("2026-11-29T12:00:00.000")
    assert soc.epoch_lo[0] == np.datetime64("2026-12-02T19:29:39.633") - np.timedelta64(
        round(5.522 * 86_400_000), "ms")


def test_load_ours_reads_what_all_vs_all_writes(tmp_path):
    tca = parse_utc("2026-11-28T10:00:00.250")
    path = tmp_path / "ours.csv"
    write_csv([PairEvent(3, 1, 900, 25544, "CALSPHERE 1", "ISS (ZARYA)", tca, 1.2345, 7.5),
               PairEvent(0, 1, 25544, 901, "ISS (ZARYA)", "X", tca + 0.5, 9.0, 0.1)], path)
    ours = load_ours(path)

    assert ours.id_lo.tolist() == [900, 901]
    assert ours.id_hi.tolist() == [25544, 25544]
    assert ours.name_lo.tolist() == ["CALSPHERE 1", "X"]
    # The CSV keeps milliseconds (truncated): 1 ms of rounding is fine.
    assert abs(ours.tca[0] - np.datetime64("2026-11-28T10:00:00.250")) <= np.timedelta64(1, "ms")
    assert ours.miss_km.tolist() == [1.2345, 9.0]
    assert ours.speed_kms.tolist() == [7.5, 0.1]


def test_load_companions_orders_pairs(tmp_path):
    path = tmp_path / "comp.csv"
    path.write_text("norad_a,name_a,norad_b,name_b\n25544,ISS,900,X\n1,A,2,B\n",
                    encoding="utf-8")
    assert load_companions(path) == {(900, 25544), (1, 2)}


def test_load_status(tmp_path):
    path = tmp_path / "satcat.csv"
    path.write_text("﻿OBJECT_NAME,NORAD_CAT_ID,OPS_STATUS_CODE\n"
                    "A,900,+\nB,58536,P\nC,7,\n", encoding="utf-8")
    assert load_status(path) == {900: "+", 58536: "P", 7: ""}


def test_lookup():
    look = Lookup(np.array([30, 10, 20]), np.array(["c", "a", "b"]), "?")
    ids = np.array([10, 15, 30, 99, 5])
    assert look(ids).tolist() == ["a", "?", "c", "?", "?"]
    assert look.contains(ids).tolist() == [True, False, True, False, False]


def test_jd_to_ms():
    assert jd_to_ms(parse_utc("2026-11-27T13:00")) == np.datetime64("2026-11-27T13:00:00.000")


# ----------------------------------------------------------------------------
# Matching
# ----------------------------------------------------------------------------

def test_match_same_pair_within_tolerance():
    a = events([(1, 2, "2026-11-28T10:00:00"), (1, 3, "2026-11-28T10:00:00")])
    b = events([(1, 3, "2026-11-28T10:04:59"), (1, 2, "2026-11-28T09:58:00")])
    i, j = match(a, b, tol_s=300)
    assert sorted(zip(i.tolist(), j.tolist())) == [(0, 1), (1, 0)]


def test_match_respects_the_tolerance():
    a = events([(1, 2, "2026-11-28T10:00:00")])
    b = events([(1, 2, "2026-11-28T10:05:01")])
    assert len(match(a, b, tol_s=300)[0]) == 0
    assert len(match(a, b, tol_s=302)[0]) == 1


def test_match_never_mixes_pairs():
    a = events([(1, 2, "2026-11-28T10:00:00")])
    b = events([(1, 3, "2026-11-28T10:00:00"), (2, 3, "2026-11-28T10:00:00"),
                (2, 1, "2026-11-28T10:00:00")])  # (2, 1) is not stored ordered
    assert len(match(a, b)[0]) == 0


def test_match_is_one_to_one_and_takes_the_closest():
    a = events([(1, 2, "2026-11-28T10:00:00"), (1, 2, "2026-11-28T10:00:10")])
    b = events([(1, 2, "2026-11-28T10:00:08")])
    i, j = match(a, b)
    assert i.tolist() == [1] and j.tolist() == [0]


def test_match_several_passes_of_the_same_pair():
    # Two passes half an orbit apart: each matches its own.
    a = events([(1, 2, "2026-11-28T10:00:00"), (1, 2, "2026-11-28T10:47:00")])
    b = events([(1, 2, "2026-11-28T10:47:02"), (1, 2, "2026-11-28T10:00:01")])
    i, j = match(a, b)
    assert sorted(zip(i.tolist(), j.tolist())) == [(0, 1), (1, 0)]


def test_match_empty():
    a = events([(1, 2, "2026-11-28T10:00:00")])
    assert len(match(a, a.select(np.zeros(1, bool)))[0]) == 0


@pytest.mark.parametrize("seed", range(10))
def test_match_against_brute_force(seed):
    # Random events with well separated passes: the matching must be
    # exactly "same pair and |dt| <= tol".
    rng = np.random.default_rng(seed)
    t0 = np.datetime64("2026-11-27T13:00:00.000")

    def random_events(n):
        lo = rng.integers(1, 6, n)
        hi = lo + rng.integers(1, 4, n)
        slot = rng.integers(0, 200, n)  # passes 1 h apart
        return lo, hi, slot

    lo, hi, slot = random_events(150)
    keep = np.unique(np.stack([lo, hi, slot]), axis=1, return_index=True)[1]
    lo, hi, slot = lo[keep], hi[keep], slot[keep]
    a = events([(int(x), int(y), t0 + np.timedelta64(int(s) * 3600_000, "ms"))
                for x, y, s in zip(lo, hi, slot)])
    take = rng.random(len(a)) < 0.7
    jitter = rng.integers(-400_000, 400_000, len(a))  # up to +-400 s
    b = events([(int(x), int(y), t + np.timedelta64(int(d), "ms"))
                for x, y, t, d in zip(a.id_lo[take], a.id_hi[take], a.tca[take], jitter[take])])

    i, j = match(a, b, tol_s=300)
    expected = sorted((int(k), n) for n, k in enumerate(np.flatnonzero(take))
                      if abs(jitter[k]) <= 300_000)
    assert sorted(zip(i.tolist(), j.tolist())) == expected


# ----------------------------------------------------------------------------
# Comparison
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("name, expected", [
    ("STARLINK-31037", "STARLINK"), ("ONEWEB-0456", "ONEWEB"),
    ("QIANFAN-81", "QIANFAN"), ("ISS (ZARYA)", "ISS"), ("2024-001A", ""),
])
def test_constellation(name, expected):
    assert constellation(name) == expected


def test_in_window_drops_the_edges():
    ev = events([(1, 2, "2026-11-27T13:00:30"), (1, 2, "2026-11-27T13:01:00"),
                 (1, 2, "2026-11-28T12:59:00"), (1, 2, "2026-11-28T12:59:30")])
    start = np.datetime64("2026-11-27T13:00:00.000")
    end = np.datetime64("2026-11-28T13:00:00.000")
    assert in_window(ev, start, end, edge_s=60).tolist() == [False, True, True, False]


def test_same_elements():
    soc = events([(1, 2, "2026-11-28T10:00:00")] * 3)
    soc.epoch_lo = np.array(["2026-11-27T00:00:00", "2026-11-27T00:00:00",
                             "2026-11-27T00:00:00"], dtype="datetime64[ms]")
    soc.epoch_hi = np.array(["2026-11-26T12:00:00", "2026-11-26T12:02:00",
                             "2026-11-26T18:00:00"], dtype="datetime64[ms]")
    ours = Lookup(np.array([1, 2]), np.array(["2026-11-27T00:00:00", "2026-11-26T12:00:30"],
                                             dtype="datetime64[ms]"), np.datetime64("NaT", "ms"))
    # 30 s and 90 s apart: same (DSE resolution); 6 h apart: different.
    assert same_elements(soc, ours, tol_days=0.002).tolist() == [True, True, False]


def test_compare_end_to_end():
    start = parse_utc("2026-11-28T00:00")
    soc = events([(10, 20, "2026-11-28T10:00:00"),    # found by us
                  (10, 30, "2026-11-28T11:00:00"),    # missed by us
                  (10, 99, "2026-11-28T12:00:00"),    # 99 is not in our catalog
                  (30, 40, "2026-11-28T15:00:00")])   # our companions
    soc.miss_km = np.array([1.5, 4.9, 0.3, 0.1])
    soc.epoch_lo = np.array(["2026-11-27T00:00"] * 4, dtype="datetime64[ms]")
    soc.epoch_hi = np.array(["2026-11-27T00:00", "2026-11-26T00:00", "2026-11-27T00:00",
                             "2026-11-27T00:00"], dtype="datetime64[ms]")
    ours = events([(10, 20, "2026-11-28T10:00:00.100"),   # = SOCRATES event 0
                   (20, 30, "2026-11-28T13:00:00"),       # SOCRATES does not have it
                   (30, 40, "2026-11-28T14:00:00")], miss=2.0)
    ours.name_lo = np.array(["SAT-1", "STARLINK-1", "STARLINK-2"])
    ours.name_hi = np.array(["OTHER", "STARLINK-3", "STARLINK-4"])
    ids = np.array([10, 20, 30, 40])
    epochs = np.full(4, parse_utc("2026-11-27T00:00"))
    status = {10: "+", 20: "+", 30: "+", 40: "-"}

    c = compare(soc, ours, ids, epochs, status, {(30, 40)}, start, days=1.0)

    assert c.comparable.tolist() == [True, True, False, False]
    assert c.companion.tolist() == [False, False, False, True]
    assert c.same.tolist() == [True, False, False, False]
    assert c.soc_idx.tolist() == [0] and c.ours_idx.tolist() == [0]
    assert c.group.tolist() == ["other", "fleet", "same name"]

    text = report(c)
    assert "with an object not in our catalog (not comparable): 1" in text
    assert "between our companions (always within 10 km, not comparable): 1" in text
    assert "same elements               1 / 1         = 100.00%" in text
    assert "different elements          0 / 1         =   0.00%" in text
