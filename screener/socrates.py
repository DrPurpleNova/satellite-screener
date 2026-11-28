"""Compare our all-vs-all close approaches with CelesTrak SOCRATES.

SOCRATES screens the active satellites against the whole catalog with
SGP4, over 7 days, under 5 km. If we use the same physics on the same
data we must find the same events, so the comparison works as an
external test of the whole pipeline. Differences that remain must have
a reason (different element sets, objects we do not have, pairs that
SOCRATES skips on purpose): the report sorts them out.

Inputs, all in data/socrates/ (see notes on how to download them):
    socrates_*.csv   SOCRATES raw results (sort-minRange.csv)
    events_ours.csv  python -m screener.all_vs_all on the same window
                     (and events_ours_companions.csv, written with it)
    active_*.json    the catalog used for events_ours.csv
    satcat_*.csv     CelesTrak SATCAT records (operational status)

Usage:
    python -m screener.socrates --start 2026-11-27T13:00
"""

import argparse
import csv
import re
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from screener.all_vs_all import companions_path
from screener.catalog import load_catalog, parse_utc

DEFAULT_DIR = Path("data/socrates")
SOCRATES_KM = 5.0        # SOCRATES computation threshold
TCA_TOL_S = 300.0        # max |TCA difference| for two events to match
SAME_EPOCH_DAYS = 0.002  # DSE has 3 decimals (86 s): epochs closer than this are equal
EDGE_S = 60.0            # events this close to the window edges are ignored
UNIX_JD = 2440587.5      # Julian date of 1970-01-01T00:00 UTC
MS_PER_DAY = 86_400_000


def jd_to_ms(jd: np.ndarray | float) -> np.ndarray:
    """Julian dates as datetime64[ms] (UTC)."""
    ms = np.round((np.asarray(jd, dtype=np.float64) - UNIX_JD) * MS_PER_DAY)
    return ms.astype(np.int64).astype("datetime64[ms]")


def to_seconds(delta: np.ndarray) -> np.ndarray:
    """timedelta64 array as float seconds."""
    return delta.astype("timedelta64[ms]").astype(np.float64) / 1000.0


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------

@dataclass
class Events:
    """Close approaches as aligned arrays. Each pair is stored with the
    smaller NORAD id first, so the same pair always looks the same."""

    id_lo: np.ndarray       # int64
    id_hi: np.ndarray       # int64
    name_lo: np.ndarray     # str
    name_hi: np.ndarray     # str
    tca: np.ndarray         # datetime64[ms], UTC
    miss_km: np.ndarray     # float64
    speed_kms: np.ndarray   # float64
    # SOCRATES only: epoch of the element set it used for each object.
    epoch_lo: np.ndarray | None = None   # datetime64[ms]
    epoch_hi: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.id_lo)

    def select(self, idx: np.ndarray) -> "Events":
        """The events picked by a boolean mask or an index array."""
        return Events(**{f.name: (None if getattr(self, f.name) is None
                                  else getattr(self, f.name)[idx])
                         for f in fields(self)})


def ordered(id1, id2, *columns_1_2):
    """Swap the columns of each row so that the smaller id comes first.

    columns_1_2: pairs (col_1, col_2) that must be swapped together with
    the ids. Returns id_lo, id_hi, then (col_lo, col_hi) for each pair.
    """
    swap = id1 > id2
    out = [np.where(swap, id2, id1), np.where(swap, id1, id2)]
    for c1, c2 in columns_1_2:
        out.append((np.where(swap, c2, c1), np.where(swap, c1, c2)))
    return out


NAME_STATUS = re.compile(r"^(.*?)\s*\[(.)\]\s*$")


def split_status(name: str) -> tuple[str, str]:
    """"STARLINK-31037 [+]" -> ("STARLINK-31037", "+"); no brackets -> (name, "")."""
    m = NAME_STATUS.match(name)
    return (m.group(1), m.group(2)) if m else (name.strip(), "")


def load_socrates(path: str | Path) -> Events:
    """Read the SOCRATES raw CSV (format: celestrak.org/SOCRATES/socrates-format.php).

    TCA is UTC. DSE = days from the element set epoch to TCA, so the epoch
    SOCRATES used is TCA - DSE.
    """
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    col = lambda key, dtype: np.array([r[key] for r in rows], dtype=dtype)  # noqa: E731

    id1, id2 = col("NORAD_CAT_ID_1", np.int64), col("NORAD_CAT_ID_2", np.int64)
    name1 = np.array([split_status(r["OBJECT_NAME_1"])[0] for r in rows], dtype=str)
    name2 = np.array([split_status(r["OBJECT_NAME_2"])[0] for r in rows], dtype=str)
    tca = np.array([r["TCA"].replace(" ", "T") for r in rows], dtype="datetime64[ms]")
    dse1 = np.round(col("DSE_1", np.float64) * MS_PER_DAY).astype("timedelta64[ms]")
    dse2 = np.round(col("DSE_2", np.float64) * MS_PER_DAY).astype("timedelta64[ms]")

    id_lo, id_hi, names, epochs = ordered(id1, id2, (name1, name2), (tca - dse1, tca - dse2))
    return Events(id_lo, id_hi, names[0], names[1], tca,
                  col("TCA_RANGE", np.float64), col("TCA_RELATIVE_SPEED", np.float64),
                  epochs[0], epochs[1])


def load_ours(path: str | Path) -> Events:
    """Read the CSV written by screener.all_vs_all."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    # Our TCAs end with "+00:00": numpy wants naive UTC strings.
    tca = np.array([r["tca_utc"].removesuffix("+00:00") for r in rows], dtype="datetime64[ms]")
    id_a = np.array([r["norad_a"] for r in rows], dtype=np.int64)
    id_b = np.array([r["norad_b"] for r in rows], dtype=np.int64)
    name_a = np.array([r["name_a"] for r in rows], dtype=str)
    name_b = np.array([r["name_b"] for r in rows], dtype=str)

    id_lo, id_hi, names = ordered(id_a, id_b, (name_a, name_b))
    return Events(id_lo, id_hi, names[0], names[1], tca,
                  np.array([r["miss_km"] for r in rows], dtype=np.float64),
                  np.array([r["rel_speed_kms"] for r in rows], dtype=np.float64))


def load_companions(path: str | Path) -> set[tuple[int, int]]:
    """Companion pairs written by screener.all_vs_all, as (id_lo, id_hi)."""
    with open(path, encoding="utf-8", newline="") as f:
        return {tuple(sorted((int(r["norad_a"]), int(r["norad_b"]))))
                for r in csv.DictReader(f)}


def load_status(path: str | Path) -> dict[int, str]:
    """NORAD id -> operational status code from a CelesTrak SATCAT CSV
    ("+" operational, "P" partially, "B" backup, "S" spare, "X" extended...)."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {int(r["NORAD_CAT_ID"]): r["OPS_STATUS_CODE"].strip() for r in csv.DictReader(f)}


class Lookup:
    """Vectorized dictionary from NORAD ids to values (missing -> default)."""

    def __init__(self, ids: np.ndarray, values: np.ndarray, default):
        order = np.argsort(ids)
        self.ids, self.values, self.default = ids[order], values[order], default

    def contains(self, ids: np.ndarray) -> np.ndarray:
        pos = np.clip(np.searchsorted(self.ids, ids), 0, max(len(self.ids) - 1, 0))
        return (self.ids[pos] == ids) if len(self.ids) else np.zeros(len(ids), bool)

    def __call__(self, ids: np.ndarray) -> np.ndarray:
        found = self.contains(ids)
        pos = np.clip(np.searchsorted(self.ids, ids), 0, max(len(self.ids) - 1, 0))
        out = np.full(len(ids), self.default, dtype=self.values.dtype)
        out[found] = self.values[pos[found]]
        return out


# ----------------------------------------------------------------------------
# Matching
# ----------------------------------------------------------------------------

def match(a: Events, b: Events, tol_s: float = TCA_TOL_S) -> tuple[np.ndarray, np.ndarray]:
    """Pair up events of a and b: same pair of objects, |TCA difference|
    <= tol_s, each event used at most once. Returns aligned index arrays.

    1. Candidates. Every event becomes one sortable integer
           v = pair_index * 2^31 + milliseconds since t0
       so that sorting by v groups the events by pair and, inside a pair,
       orders them by TCA. For each event of a, two binary searches
       (searchsorted) in the sorted v of b give the range of b events of
       the same pair within the tolerance. No loop over pairs.
    2. One to one. The candidates are taken in order of increasing |dTCA|,
       skipping events already used (greedy). Two passes of the same pair
       are about half an orbit apart (> 45 min), far more than the
       tolerance, so in practice each event has at most one candidate and
       the greedy choice is the obvious one.
    """
    if len(a) == 0 or len(b) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)

    key_a = (a.id_lo << 20) | a.id_hi       # ids < 2^20 (1,048,576)
    key_b = (b.id_lo << 20) | b.id_hi
    assert max(a.id_hi.max(), b.id_hi.max()) < (1 << 20), "NORAD id too large"
    _, pair = np.unique(np.concatenate([key_a, key_b]), return_inverse=True)
    t0 = min(a.tca.min(), b.tca.min())
    t_ms = np.concatenate([a.tca - t0, b.tca - t0]).astype(np.int64)
    tol_ms = int(round(tol_s * 1000))
    assert t_ms.max() + tol_ms < (1 << 30), "time span too long"
    v = (pair.astype(np.int64) << 31) + t_ms
    va, vb = v[:len(a)], v[len(a):]

    order_b = np.argsort(vb, kind="stable")
    vb_sorted = vb[order_b]
    lo = np.searchsorted(vb_sorted, va - tol_ms, side="left")
    hi = np.searchsorted(vb_sorted, va + tol_ms, side="right")

    # Expand the ranges [lo, hi) into flat candidate lists (as in stage 3).
    counts = hi - lo
    ia = np.repeat(np.arange(len(a)), counts)
    offset = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    ib = order_b[np.repeat(lo, counts) + offset]

    dt = np.abs(va[ia] - vb[ib])
    by_dt = np.argsort(dt, kind="stable")
    used_a = np.zeros(len(a), bool)
    used_b = np.zeros(len(b), bool)
    out_a, out_b = [], []
    for i, j in zip(ia[by_dt].tolist(), ib[by_dt].tolist()):
        if not used_a[i] and not used_b[j]:
            used_a[i] = used_b[j] = True
            out_a.append(i)
            out_b.append(j)
    return np.array(out_a, np.int64), np.array(out_b, np.int64)


# ----------------------------------------------------------------------------
# Comparison
# ----------------------------------------------------------------------------

def constellation(name: str) -> str:
    """First word of the name, letters only: "STARLINK-31037" -> "STARLINK".

    An approximation of SOCRATES' fleets, which it builds from its own data.
    """
    m = re.match(r"[A-Z]+", name.strip().upper())
    return m.group(0) if m else ""


def in_window(ev: Events, start: np.datetime64, end: np.datetime64,
              edge_s: float = EDGE_S) -> np.ndarray:
    """Events whose TCA is inside the window, away from its edges: at the
    edges we report the minimum on the border, SOCRATES may not."""
    edge = np.timedelta64(int(edge_s * 1000), "ms")
    return (ev.tca >= start + edge) & (ev.tca <= end - edge)


def same_elements(soc: Events, epoch_of: Lookup, tol_days: float = SAME_EPOCH_DAYS) -> np.ndarray:
    """SOCRATES events computed with exactly our element sets (both objects)."""
    tol = np.timedelta64(int(tol_days * MS_PER_DAY), "ms")
    ours_lo, ours_hi = epoch_of(soc.id_lo), epoch_of(soc.id_hi)
    return (np.abs(soc.epoch_lo - ours_lo) <= tol) & (np.abs(soc.epoch_hi - ours_hi) <= tol)


def summary(x: np.ndarray) -> tuple[float, float, float]:
    """Median, 95th percentile and maximum of |x| (NaN if empty)."""
    if len(x) == 0:
        return (float("nan"),) * 3
    a = np.abs(x)
    return float(np.median(a)), float(np.percentile(a, 95)), float(a.max())


@dataclass
class Comparison:
    soc: Events            # SOCRATES events in the window
    ours: Events           # our events in the window
    comparable: np.ndarray  # bool per soc event: both objects in our catalog, not companions
    companion: np.ndarray   # bool per soc event: the pair is one of our companions
    same: np.ndarray        # bool per soc event: comparable, with our element sets
    soc_idx: np.ndarray     # matched pairs: index into soc ...
    ours_idx: np.ndarray    # ... and into ours
    group: np.ndarray       # str per our event: "fleet", "same name", "other"


def compare(soc: Events, ours: Events, catalog_ids: np.ndarray, epochs_jd: np.ndarray,
            status: dict[int, str], companions: set[tuple[int, int]],
            start_jd: float, days: float, tol_s: float = TCA_TOL_S) -> Comparison:
    start = jd_to_ms(start_jd)
    end = start + np.timedelta64(int(round(days * MS_PER_DAY)), "ms")
    soc = soc.select(in_window(soc, start, end))
    ours = ours.select(in_window(ours, start, end))

    known = Lookup(catalog_ids, np.ones(len(catalog_ids), bool), False)
    # Companion pairs never get farther apart than our threshold: we report
    # the pair once, SOCRATES reports every minimum of their distance.
    companion = np.array([p in companions for p in zip(soc.id_lo.tolist(),
                                                        soc.id_hi.tolist())], bool)
    comparable = known(soc.id_lo) & known(soc.id_hi) & ~companion
    epoch_of = Lookup(catalog_ids, jd_to_ms(epochs_jd), np.datetime64("NaT", "ms"))
    same = comparable & same_elements(soc, epoch_of)

    # Match only the comparable SOCRATES events, against ALL our events (10 km).
    cidx = np.flatnonzero(comparable)
    i, j = match(soc.select(cidx), ours, tol_s)

    ids = np.array(list(status), dtype=np.int64)
    codes = np.array(list(status.values()), dtype="<U1")
    status_of = Lookup(ids, codes, "")
    both_op = (status_of(ours.id_lo) == "+") & (status_of(ours.id_hi) == "+")
    c_lo = np.array([constellation(n) for n in ours.name_lo])
    c_hi = np.array([constellation(n) for n in ours.name_hi])
    same_name = (c_lo == c_hi) & (c_lo != "")
    group = np.where(same_name & both_op, "fleet", np.where(same_name, "same name", "other"))

    return Comparison(soc, ours, comparable, companion, same, cidx[i], j, group)


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------

def pct(k: int, n: int) -> str:
    return f"{k:>9,} / {n:<9,} = {100 * k / n:6.2f}%" if n else f"{k:>9,} / {n:<9,}"


def report(c: Comparison, top: int = 10) -> str:
    lines = []
    out = lines.append
    soc, ours = c.soc, c.ours
    matched_soc = np.zeros(len(soc), bool)
    matched_soc[c.soc_idx] = True
    matched_ours = np.zeros(len(ours), bool)
    matched_ours[c.ours_idx] = True

    out(f"SOCRATES events in the window: {len(soc):,}")
    out(f"  with an object not in our catalog (not comparable): "
        f"{(~c.comparable & ~c.companion).sum():,}")
    out(f"  between our companions (always within 10 km, not comparable): "
        f"{c.companion.sum():,}")
    out(f"  comparable: {c.comparable.sum():,} "
        f"(same element sets: {c.same.sum():,}, different: {(c.comparable & ~c.same).sum():,})")
    out(f"Our events in the window: {len(ours):,} under 10 km, "
        f"{(ours.miss_km <= SOCRATES_KM).sum():,} under {SOCRATES_KM:g} km")
    out("")

    out("RECALL: comparable SOCRATES events found in our list (under 10 km)")
    for label, mask in [("all", c.comparable), ("same elements", c.same),
                        ("different elements", c.comparable & ~c.same)]:
        out(f"  {label:<19} {pct(int((matched_soc & mask).sum()), int(mask.sum()))}")
    out("  by SOCRATES miss distance (all comparable):")
    for lo_km in range(int(SOCRATES_KM)):
        mask = c.comparable & (soc.miss_km >= lo_km) & (soc.miss_km < lo_km + 1)
        out(f"    {lo_km}-{lo_km + 1} km           {pct(int((matched_soc & mask).sum()), int(mask.sum()))}")
    missed = c.comparable & ~matched_soc
    pairs_ours = set(zip(ours.id_lo.tolist(), ours.id_hi.tolist()))
    pair_seen = np.array([p in pairs_ours for p in zip(soc.id_lo[missed].tolist(),
                                                        soc.id_hi[missed].tolist())], bool)
    out(f"  missed: {missed.sum():,}, of which the pair is in our list at another TCA: "
        f"{pair_seen.sum():,}")
    out("")

    out(f"PRECISION: our events under {SOCRATES_KM:g} km found in SOCRATES")
    ours5 = ours.miss_km <= SOCRATES_KM
    for label, mask in [("all", ours5),
                        ("other", ours5 & (c.group == "other")),
                        ("same name", ours5 & (c.group == "same name")),
                        ("fleet (both +)", ours5 & (c.group == "fleet"))]:
        out(f"  {label:<19} {pct(int((matched_ours & mask).sum()), int(mask.sum()))}")
    out("  by our miss distance (excluding fleet):")
    for lo_km in range(int(SOCRATES_KM)):
        mask = ours5 & (c.group != "fleet") & (ours.miss_km >= lo_km) & (ours.miss_km < lo_km + 1)
        out(f"    {lo_km}-{lo_km + 1} km           {pct(int((matched_ours & mask).sum()), int(mask.sum()))}")
    out("")

    out("DIFFERENCES on matched events (ours - SOCRATES): median / 95% / max of |x|")
    same_m = c.same[c.soc_idx]
    d_tca = to_seconds(ours.tca[c.ours_idx] - soc.tca[c.soc_idx])
    d_miss = (ours.miss_km[c.ours_idx] - soc.miss_km[c.soc_idx]) * 1000
    d_speed = (ours.speed_kms[c.ours_idx] - soc.speed_kms[c.soc_idx]) * 1000
    for label, mask in [("same elements", same_m), ("different elements", ~same_m)]:
        out(f"  {label} ({mask.sum():,} events)")
        for name, x, unit in [("TCA", d_tca, "s"), ("miss", d_miss, "m"),
                              ("rel. speed", d_speed, "m/s")]:
            med, p95, mx = summary(x[mask])
            out(f"    {name:<11} {med:>10.3f} {p95:>10.3f} {mx:>10.3f} {unit}")
    out("")

    out(f"WORST {top} matched events with the same elements (by |miss difference|)")
    idx = np.flatnonzero(same_m)
    idx = idx[np.argsort(-np.abs(d_miss[idx]))][:top]
    out(f"  {'TCA (UTC)':<23} {'NORAD':>7} {'NORAD':>7} {'SOC km':>8} {'our km':>8} "
        f"{'dTCA s':>8} {'dmiss m':>8}")
    for k in idx:
        s, o = c.soc_idx[k], c.ours_idx[k]
        out(f"  {str(soc.tca[s]):<23} {soc.id_lo[s]:>7} {soc.id_hi[s]:>7} "
            f"{soc.miss_km[s]:>8.3f} {ours.miss_km[o]:>8.3f} {d_tca[k]:>8.3f} {d_miss[k]:>8.1f}")
    return "\n".join(lines)


def latest(folder: Path, pattern: str) -> Path:
    files = sorted(folder.glob(pattern))
    if not files:
        raise SystemExit(f"no file {pattern} in {folder}")
    return files[-1]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--start", type=parse_utc, required=True,
                   help="SOCRATES window start, ISO UTC (its 'Computation Interval')")
    p.add_argument("--days", type=float, default=7.0)
    p.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    p.add_argument("--socrates", type=Path, help="default: newest socrates_*.csv in --dir")
    p.add_argument("--ours", type=Path, help="default: events_ours.csv in --dir")
    p.add_argument("--catalog", type=Path, help="default: newest active_*.json in --dir")
    p.add_argument("--companions", type=Path,
                   help="default: the _companions.csv next to --ours")
    p.add_argument("--satcat", type=Path, help="default: newest satcat_*.csv in --dir")
    p.add_argument("--tol", type=float, default=TCA_TOL_S, help="TCA tolerance in seconds")
    args = p.parse_args(argv)

    soc_path = args.socrates or latest(args.dir, "socrates_*.csv")
    ours_path = args.ours or args.dir / "events_ours.csv"
    cat_path = args.catalog or latest(args.dir, "active_*.json")
    satcat_path = args.satcat or latest(args.dir, "satcat_*.csv")
    comp_path = args.companions or companions_path(ours_path)
    print(f"SOCRATES: {soc_path}\nOurs:     {ours_path}\nCatalog:  {cat_path}\n"
          f"SATCAT:   {satcat_path}\nCompanions: {comp_path}\n")

    cat = load_catalog(cat_path)
    c = compare(load_socrates(soc_path), load_ours(ours_path), cat.norad_ids,
                cat.epochs_jd, load_status(satcat_path), load_companions(comp_path),
                args.start, args.days, args.tol)
    print(report(c))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
