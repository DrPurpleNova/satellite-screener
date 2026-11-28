"""Export the close approaches as JSON for the web page in docs/.

The page only draws: every position it shows is computed here, with the
same SGP4 code as the screening. Two files are written:

- events.json: every event under the threshold, one compact row each, to
  search, filter and plot the timeline in the browser;
- tracks.json: for a subset of events (the closest ones), one orbit of each
  object centred on the time of closest approach (TCA), in TEME km, and the
  distance between the two over TCA +- 60 s, to draw the 3D view.

The events CSV must come from the catalog given here: before exporting,
the distance at each TCA is recomputed and compared with the CSV.

Usage:
    python -m screener.explore --km 1
    python -m screener.explore --catalog data/socrates/active_20261128.json \
        --events data/socrates/events_ours.csv --km 1
"""

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from sgp4.api import Satrec, jday

from screener.all_vs_all import DEFAULT_CSV
from screener.catalog import DEFAULT_PATH, Catalog, load_catalog
from screener.one_vs_all import jd_to_datetime

DEFAULT_DIR = Path("docs/data")
RIC_HALF_S = 60.0  # fly-by shown over TCA +- 60 s
RIC_STEP_S = 2.0
SECONDS_PER_DAY = 86400.0
SOURCE = "Orbital data: CelesTrak (celestrak.org), propagated with SGP4"


@dataclass
class Event:
    """One row of the events CSV, with the TCA kept as (jd, fraction)."""

    tca_utc: str
    jd: float      # whole Julian day (as returned by sgp4.api.jday)
    fr: float      # fraction of day: jd + fr = TCA, without losing precision
    norad_a: int
    name_a: str
    norad_b: int
    name_b: str
    miss_km: float
    rel_speed_kms: float


class MismatchError(ValueError):
    """The events were not computed from this catalog."""


def split_utc(text: str) -> tuple[float, float]:
    """ISO UTC time as (jd, fr), the two-part Julian date that sgp4 uses."""
    t = datetime.fromisoformat(text)
    if t.tzinfo is not None:
        t = t.astimezone(timezone.utc)
    return jday(t.year, t.month, t.day, t.hour, t.minute,
                t.second + t.microsecond / 1e6)


def read_events(path: str | Path, max_km: float) -> tuple[list[Event], int]:
    """Events closer than max_km, and how many rows the file has in total.

    The file can be large (millions of rows): it is read line by line and
    only the selected rows are kept in memory.
    """
    selected: list[Event] = []
    total = 0
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            total += 1
            miss = float(row["miss_km"])
            if miss >= max_km:
                continue
            jd, fr = split_utc(row["tca_utc"])
            selected.append(Event(
                tca_utc=row["tca_utc"], jd=jd, fr=fr,
                norad_a=int(row["norad_a"]), name_a=row["name_a"],
                norad_b=int(row["norad_b"]), name_b=row["name_b"],
                miss_km=miss, rel_speed_kms=float(row["rel_speed_kms"])))
    return selected, total


def positions(sat: Satrec, jd: float, fr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """TEME position and velocity (k, 3) at jd + fr[i]; NaN where SGP4 fails."""
    fr = np.asarray(fr, dtype=np.float64)
    errors, r, v = sat.sgp4_array(np.full_like(fr, jd), fr)
    r[errors != 0] = np.nan
    v[errors != 0] = np.nan
    return r, v


def period_s(sat: Satrec) -> float:
    """Orbital period in seconds, from SGP4's mean motion (rad/min)."""
    return 2 * math.pi / sat.no_kozai * 60.0


def orbit_track(sat: Satrec, jd: float, fr: float, n_points: int) -> np.ndarray:
    """n_points positions (km) over one period centred on jd + fr.

    With an odd n_points the middle point is exactly the TCA.
    """
    offsets_s = np.linspace(-0.5, 0.5, n_points) * period_s(sat)
    return positions(sat, jd, fr + offsets_s / SECONDS_PER_DAY)[0]


def ric_matrix(r: np.ndarray, v: np.ndarray) -> np.ndarray:
    """3 x 3 rotation from TEME to the local frame of an object at (r, v).

    Rows are the unit vectors R (radial, away from the Earth), I (in-track,
    roughly along the velocity) and C (cross-track, normal to the orbit
    plane), so  matrix @ d  gives the components of d along R, I, C.
    """
    radial = r / np.linalg.norm(r)
    cross = np.cross(r, v)
    cross /= np.linalg.norm(cross)
    in_track = np.cross(cross, radial)  # unit length: cross and radial are orthonormal
    return np.array([radial, in_track, cross])


def relative_ric(sat_a: Satrec, sat_b: Satrec, jd: float, fr: float,
                 half_s: float = RIC_HALF_S, step_s: float = RIC_STEP_S) -> np.ndarray:
    """Position of B relative to A (km) in A's RIC frame at TCA, over TCA +- half_s.

    The frame is frozen at TCA: over two minutes it would turn by only a few
    degrees, and a fixed frame keeps B's path a clean, nearly straight line.
    """
    n = int(round(2 * half_s / step_s)) + 1
    fr_k = fr + np.linspace(-half_s, half_s, n) / SECONDS_PER_DAY
    r_a, v_a = positions(sat_a, jd, fr_k)
    r_b, _ = positions(sat_b, jd, fr_k)
    mid = n // 2
    m = ric_matrix(r_a[mid], v_a[mid])
    # (k, 3) @ (3, 3): every relative vector rotated at once.
    return (r_b - r_a) @ m.T


def check_miss(sat_a: Satrec, sat_b: Satrec, event: Event, tol_km: float) -> None:
    """Raise MismatchError unless |r_b - r_a| at TCA matches the CSV."""
    r_a = positions(sat_a, event.jd, [event.fr])[0][0]
    r_b = positions(sat_b, event.jd, [event.fr])[0][0]
    miss = float(np.linalg.norm(r_b - r_a))
    if not abs(miss - event.miss_km) <= tol_km:  # also catches NaN
        raise MismatchError(
            f"{event.name_a} / {event.name_b} at {event.tca_utc}: the CSV says "
            f"{event.miss_km:.4f} km, this catalog gives {miss:.4f} km. "
            f"Were the events computed from a different catalog?")


def same_fleet(name_a: str, name_b: str) -> bool:
    """True if both names start with the same word, e.g. STARLINK-1234 and
    STARLINK-5678: two satellites of one constellation, flown by the same
    operator, which usually keeps them apart on purpose. Debris names such
    as "COSMOS 2251 DEB" can match by accident: this is only a display filter.
    """
    def first_word(name: str) -> str:
        return re.split(r"[\s\-(]", name.strip().upper(), maxsplit=1)[0]

    return first_word(name_a) == first_word(name_b) != ""


def pick_tracked(events: list[Event], max_tracks: int, fleet_share: float = 0.2) -> list[int]:
    """Indices of the events that get a 3D view: the closest ones.

    At most fleet_share of them may be same-fleet pairs: otherwise the
    closest events would be almost all Starlink against Starlink.
    """
    max_fleet = int(max_tracks * fleet_share)
    chosen: list[int] = []
    n_fleet = 0
    for i in sorted(range(len(events)), key=lambda i: events[i].miss_km):
        if len(chosen) == max_tracks:
            break
        if same_fleet(events[i].name_a, events[i].name_b):
            if n_fleet == max_fleet:
                continue
            n_fleet += 1
        chosen.append(i)
    return sorted(chosen)


def rounded(x: np.ndarray, digits: int) -> list:
    return np.round(x, digits).tolist()


def export(cat: Catalog, events: list[Event], total_events: int, max_km: float,
           max_tracks: int = 1000, n_points: int = 49,
           tol_km: float = 0.01) -> tuple[dict, dict]:
    """Everything the page needs, as two JSON-ready dictionaries.

    events.json: rows [seconds from t0, norad_a, norad_b, miss, v_rel,
    same_fleet (0/1), index in tracks (-1 = no 3D view)], plus one name per
    NORAD id instead of repeating the names in every row.
    """
    events = sorted(events, key=lambda e: (e.jd, e.fr))
    index = {int(n): i for i, n in enumerate(cat.norad_ids)}
    for e in events:  # the whole list must match the catalog, not only the 3D part
        for norad in (e.norad_a, e.norad_b):
            if norad not in index:
                raise MismatchError(f"NORAD {norad} ({e.tca_utc}) is not in the catalog. "
                                    f"Were the events computed from a different catalog?")
        check_miss(cat.satrecs[index[e.norad_a]], cat.satrecs[index[e.norad_b]], e, tol_km)

    track_of: dict[int, int] = {}
    tracks = []
    for i in pick_tracked(events, max_tracks):
        e = events[i]
        sat_a, sat_b = cat.satrecs[index[e.norad_a]], cat.satrecs[index[e.norad_b]]
        track_a = orbit_track(sat_a, e.jd, e.fr, n_points)
        track_b = orbit_track(sat_b, e.jd, e.fr, n_points)
        ric = relative_ric(sat_a, sat_b, e.jd, e.fr)
        if np.isnan(track_a).any() or np.isnan(track_b).any() or np.isnan(ric).any():
            continue  # SGP4 failed somewhere (e.g. an object about to re-enter)
        mid = len(ric) // 2
        track_of[i] = len(tracks)
        tracks.append({
            "ta": rounded(track_a, 1), "tb": rounded(track_b, 1),
            "ric": rounded(ric[mid], 4),                       # B from A at TCA, km
            "dist": rounded(np.linalg.norm(ric, axis=1), 4),   # km, every 2 s
        })

    # Times as seconds from the first whole hour: shorter than ISO strings.
    t0_jd, t0_fr = (events[0].jd, math.floor(events[0].fr * 24) / 24) if events else (0.0, 0.0)
    names: dict[str, str] = {}
    rows = []
    for i, e in enumerate(events):
        names[str(e.norad_a)] = e.name_a
        names[str(e.norad_b)] = e.name_b
        t = ((e.jd - t0_jd) + (e.fr - t0_fr)) * SECONDS_PER_DAY
        rows.append([round(t, 3), e.norad_a, e.norad_b, round(e.miss_km, 4),
                     round(e.rel_speed_kms, 3), int(same_fleet(e.name_a, e.name_b)),
                     track_of.get(i, -1)])

    index_data = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": SOURCE,
        "threshold_km": max_km,
        "total_events": total_events,
        "t0": jd_to_iso(t0_jd, t0_fr) if events else None,
        "columns": ["t", "a", "b", "miss", "v", "fleet", "track"],
        "names": names,
        "rows": rows,
    }
    tracks_data = {"points": n_points, "dist_step_s": RIC_STEP_S, "dist_half_s": RIC_HALF_S,
                   "tracks": tracks}
    return index_data, tracks_data


def jd_to_iso(jd: float, fr: float) -> str:
    """(jd, fr) back to an ISO UTC string, to the millisecond."""
    t = jd_to_datetime(jd) + timedelta(days=fr)
    return t.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def write_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"))  # compact: no spaces


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--catalog", default=str(DEFAULT_PATH),
                   help="the catalog the events were computed from")
    p.add_argument("--events", default=str(DEFAULT_CSV), help="events CSV from all_vs_all")
    p.add_argument("--km", type=float, default=1.0, help="keep events closer than this (default 1)")
    p.add_argument("--max-tracks", type=int, default=1000,
                   help="events with a 3D view, the closest (default 1000)")
    p.add_argument("--points", type=int, default=49, help="points per orbit (odd, default 49)")
    p.add_argument("--tol", type=float, default=0.01,
                   help="allowed difference from the CSV distance, km (default 0.01)")
    p.add_argument("--out-dir", default=str(DEFAULT_DIR))
    args = p.parse_args(argv)
    if args.points < 3 or args.points % 2 == 0:
        p.error("--points must be odd and >= 3, so that the middle point is the TCA")

    cat = load_catalog(args.catalog)
    events, total = read_events(args.events, args.km)
    print(f"{total:,} events in {args.events}; exporting {len(events):,} under {args.km:g} km")
    try:
        index_data, tracks_data = export(cat, events, total, args.km, args.max_tracks,
                                         args.points, args.tol)
    except MismatchError as exc:
        print(f"Error: {exc}")
        return 1

    out_dir = Path(args.out_dir)
    for name, data in (("events.json", index_data), ("tracks.json", tracks_data)):
        write_json(data, out_dir / name)
        size = (out_dir / name).stat().st_size / 1e6
        print(f"  {out_dir / name}: {size:.1f} MB")
    print(f"{len(tracks_data['tracks']):,} events with a 3D view")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
