"""Screen every pair of the catalog for close approaches.

Checking all ~143 M pairs at every time step would take days. Instead, at
each step a uniform spatial grid finds only the pairs that are near each
other, and the stage 2 funnel takes it from there:

1. Spatial grid (cell hashing): pairs whose sampled distance is below the
   padded threshold, without ever looking at the pairs that are far apart.
2. Local minima of each pair's sampled distance.
3. Quadratic interpolation of the relative position (one_vs_all.quadratic_min).
4. Exact refinement with SGP4 on the single pair (one_vs_all.refine).

Pairs that never get farther apart than the threshold (modules and
spacecraft docked together) are reported apart as companions.

Usage:
    python -m screener.all_vs_all --km 10
    python -m screener.all_vs_all --km 10 --start 2026-11-27T13:00   # fixed window
"""

import argparse
import csv
import itertools
import sys
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from screener.catalog import DEFAULT_PATH, Catalog, load_catalog, now_jd, parse_utc
from screener.one_vs_all import (
    INTERP_MARGIN_KM,
    MAX_REL_SPEED_KMS,
    jd_to_datetime,
    quadratic_min,
    refine,
)
from screener.propagate import Chunk, propagate_chunks, time_grid

# A 20 s step keeps the search radius small (10 + 22 * 10 = 230 km) without
# too many steps: the fastest trade-off measured on the real catalog.
DEFAULT_STEP_S = 20.0
DEFAULT_CSV = Path("data/events_all.csv")

# Cell coordinates are packed into one int64 key, 20 bits each (3 x 20 = 60
# bits). BIAS shifts them to positive numbers.
KEY_BITS = 20
KEY_BASE = 1 << KEY_BITS
BIAS = KEY_BASE // 2

# The cell itself plus the 13 neighbours "after" it in lexicographic order:
# the other 13 are "before" it, so each pair of cells is visited only once.
HALF_NEIGHBOURS = [(0, 0, 0)] + [o for o in itertools.product((-1, 0, 1), repeat=3)
                                 if o > (0, 0, 0)]


@dataclass
class PairEvent:
    """One close approach between two catalog objects (index_a < index_b)."""

    index_a: int
    index_b: int
    norad_a: int
    norad_b: int
    name_a: str
    name_b: str
    tca_jd: float         # time of closest approach, Julian date (UTC)
    miss_km: float        # distance at TCA
    rel_speed_kms: float  # relative speed at TCA

    @property
    def tca(self) -> datetime:
        return jd_to_datetime(self.tca_jd)


@dataclass
class Stats:
    """How many cases survived each level of the funnel."""

    steps: int = 0        # time steps scanned
    close: int = 0        # level 1: (pair, step) with sampled distance < cell
    minima: int = 0       # level 2: local minima among them
    candidates: int = 0   # level 3: interpolated miss under threshold + margin
    events: int = 0       # level 4: exact miss under threshold
    companions: int = 0   # pairs always within the threshold


def pack(cells: np.ndarray) -> np.ndarray:
    """(m, 3) integer cell coordinates (already biased) -> (m,) int64 keys."""
    return (cells[:, 0] * KEY_BASE + cells[:, 1]) * KEY_BASE + cells[:, 2]


def close_pairs(x: np.ndarray, cell_km: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All pairs of points closer than cell_km, using a uniform grid.

    x has shape (n, 3); rows with NaN are ignored. Returns (i, j, d): point
    indices with i < j and their distance, in no particular order.
    """
    empty = np.empty(0, dtype=np.intp)
    points = np.nonzero(np.isfinite(x).all(axis=1))[0]
    if len(points) < 2:
        return empty, empty, np.empty(0)

    # Cube of side cell_km: two points closer than cell_km differ by less
    # than cell_km in every coordinate, so their cells differ by at most 1.
    cells = np.floor(x[points] / cell_km).astype(np.int64)
    if np.abs(cells).max() >= BIAS - 1:
        raise ValueError(f"cell_km={cell_km} is too small for points this far apart")
    keys = pack(cells + BIAS)

    # Sort by key: the points of each cell become one contiguous run.
    order = np.argsort(keys)
    keys = keys[order]
    points = points[order]
    is_first = np.empty(len(keys), dtype=bool)
    is_first[0] = True
    is_first[1:] = keys[1:] != keys[:-1]
    start = np.nonzero(is_first)[0]          # where each occupied cell begins
    count = np.diff(np.append(start, len(keys)))
    cell_keys = keys[start]                  # sorted, one per occupied cell

    found_a: list[np.ndarray] = []
    found_b: list[np.ndarray] = []
    for dx, dy, dz in HALF_NEIGHBOURS:
        # Moving by one cell adds a constant to the packed key.
        shift = (dx * KEY_BASE + dy) * KEY_BASE + dz
        wanted = cell_keys + shift
        pos = np.searchsorted(cell_keys, wanted)
        pos[pos == len(cell_keys)] = 0       # any index: the check below fails
        hit = cell_keys[pos] == wanted
        ca = np.nonzero(hit)[0]              # cell A ...
        cb = pos[hit]                        # ... and its neighbour B
        na, nb = count[ca], count[cb]
        size = na * nb                       # point pairs of each cell pair
        total = int(size.sum())
        if total == 0:
            continue
        # Number the pairs of each block q = 0 .. na*nb - 1 and read the
        # na x nb table row by row: point q // nb of A, point q % nb of B.
        block = np.repeat(np.arange(len(size)), size)
        q = np.arange(total) - np.repeat(np.cumsum(size) - size, size)
        nb_rep = nb[block]
        a = start[ca][block] + q // nb_rep
        b = start[cb][block] + q % nb_rep
        if (dx, dy, dz) == (0, 0, 0):
            keep = a < b                     # same cell: each pair once, no self
            a, b = a[keep], b[keep]
        found_a.append(points[a])
        found_b.append(points[b])

    if not found_a:
        return empty, empty, np.empty(0)
    a = np.concatenate(found_a)
    b = np.concatenate(found_b)
    d = np.linalg.norm(x[a] - x[b], axis=1)
    near = d < cell_km                       # the cube is bigger than the sphere
    a, b, d = a[near], b[near], d[near]
    return np.minimum(a, b), np.maximum(a, b), d


def find_pair_candidates(
    chunks: Iterable[Chunk],
    n: int,
    threshold_km: float,
    step_s: float,
    max_rel_speed_kms: float = MAX_REL_SPEED_KMS,
    stats: Stats | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Levels 1-3 for every pair. Return (a, b, steps, companions).

    a, b, steps: the two catalog indices (a < b) of each candidate and the
    time-grid index of the sample closest to its minimum. companions: shape
    (m, 2), the pairs whose sampled distance is within threshold_km at
    every step.
    """
    stats = stats if stats is not None else Stats()
    # Same padding as stage 2: worst-case gap between the true minimum and
    # the nearest sample. It is also the side of the grid cells.
    cell_km = threshold_km + max_rel_speed_kms * step_s / 2
    keep_km = threshold_km + INTERP_MARGIN_KM

    found_a: list[np.ndarray] = []
    found_b: list[np.ndarray] = []
    found_step: list[np.ndarray] = []
    # Pairs within threshold_km at some step, and at how many steps.
    near_keys = np.empty(0, dtype=np.int64)
    near_counts = np.empty(0, dtype=np.int64)

    def distance(r: np.ndarray, edge: np.ndarray, a, b, col: int) -> np.ndarray:
        """Distance of pairs (a, b) at column col; +inf outside the window."""
        if edge[col]:
            return np.full(len(a), np.inf)
        return np.linalg.norm(r[b, col] - r[a, col], axis=1)

    def scan(r: np.ndarray, edge: np.ndarray, first_step: int) -> None:
        """Check the inner columns of r (each one needs both neighbours).
        edge marks the virtual columns before/after the window;
        first_step is the time-grid index of column 0."""
        nonlocal near_keys, near_counts
        step_keys = []
        for col in range(1, r.shape[1] - 1):
            # Level 1: the grid.
            a, b, d = close_pairs(r[:, col], cell_km)
            stats.steps += 1
            stats.close += len(a)
            step_keys.append(a[d <= threshold_km] * n + b[d <= threshold_km])

            # Level 2: is this sample a local minimum of the pair's distance?
            d_prev = distance(r, edge, a, b, col - 1)
            d_next = distance(r, edge, a, b, col + 1)
            is_min = (d < d_prev) & (d <= d_next)
            a, b = a[is_min], b[is_min]
            stats.minima += len(a)

            # Level 3: interpolate the relative position around the minimum.
            _, miss = quadratic_min(r[b, col - 1] - r[a, col - 1],
                                    r[b, col] - r[a, col],
                                    r[b, col + 1] - r[a, col + 1])
            keep = ~(miss >= keep_km)  # NaN (edge of the window): keep
            found_a.append(a[keep])
            found_b.append(b[keep])
            found_step.append(np.full(int(keep.sum()), first_step + col))

        if not step_keys:
            return
        # Add this chunk's "near" steps to the running count of each pair.
        keys, counts = np.unique(np.concatenate(step_keys), return_counts=True)
        all_keys = np.concatenate([near_keys, keys])
        all_counts = np.concatenate([near_counts, counts])
        near_keys, inverse = np.unique(all_keys, return_inverse=True)
        near_counts = np.bincount(inverse, weights=all_counts).astype(np.int64)

    prev = None       # last 2 columns of the previous chunk
    prev_edge = None
    n_steps = 0
    for chunk in chunks:
        if prev is None:
            # A virtual column before the first sample (distance +inf), so
            # that the first sample can count as a minimum.
            prev = np.full((n, 1, 3), np.nan)
            prev_edge = np.array([True])
        t = chunk.r.shape[1]
        first_step = chunk.start_index - prev.shape[1]
        r = np.concatenate([prev, chunk.r], axis=1)
        edge = np.concatenate([prev_edge, np.zeros(t, dtype=bool)])
        scan(r, edge, first_step)

        # copy(): a slice would keep the whole chunk alive in memory.
        prev = r[:, -2:].copy()
        prev_edge = edge[-2:].copy()
        n_steps = chunk.start_index + t
        del r

    if prev is not None:
        # A virtual column after the last sample: judge the last one too.
        r = np.concatenate([prev, np.full((n, 1, 3), np.nan)], axis=1)
        edge = np.concatenate([prev_edge, [True]])
        scan(r, edge, n_steps - 2)

    a = np.concatenate(found_a) if found_a else np.empty(0, dtype=np.intp)
    b = np.concatenate(found_b) if found_b else np.empty(0, dtype=np.intp)
    steps = np.concatenate(found_step) if found_step else np.empty(0, dtype=np.intp)

    # Companions: near at every single step of the window. Their wobbles
    # are not close approaches, so their candidates go.
    companion_keys = near_keys[near_counts == n_steps] if n_steps else near_keys[:0]
    keep = ~np.isin(a * n + b, companion_keys)
    a, b, steps = a[keep], b[keep], steps[keep]
    companions = np.stack([companion_keys // n, companion_keys % n], axis=1)

    stats.candidates = len(a)
    stats.companions = len(companions)
    return a, b, steps, companions


def screen_all(
    cat: Catalog,
    threshold_km: float,
    start_jd: float,
    days: float = 7.0,
    step_s: float = DEFAULT_STEP_S,
    chunk_steps: int = 360,
    stats: Stats | None = None,
    chunks: Iterable[Chunk] | None = None,
) -> tuple[list[PairEvent], np.ndarray]:
    """Close approaches between any two objects of cat under threshold_km,
    sorted by TCA, and the companion pairs (see find_pair_candidates).

    chunks: pass your own iterable over propagate_chunks (e.g. to show
    progress); by default it is created here.
    """
    stats = stats if stats is not None else Stats()
    if chunks is None:
        chunks = propagate_chunks(cat.sats, start_jd, days, step_s, chunk_steps)
    a, b, steps, companions = find_pair_candidates(
        chunks, len(cat), threshold_km, step_s, stats=stats)

    jd0, fr = time_grid(start_jd, days, step_s)
    last = len(fr) - 1
    events = []
    for i, j, k in zip(a.tolist(), b.tolist(), steps.tolist()):
        # The true minimum lies between the two neighbouring samples.
        result = refine(cat.satrecs[i], cat.satrecs[j], jd0,
                        fr[max(k - 1, 0)], fr[min(k + 1, last)])
        if result is None:
            continue
        fr_tca, miss, speed = result
        if miss <= threshold_km:
            events.append(PairEvent(i, j, int(cat.norad_ids[i]), int(cat.norad_ids[j]),
                                    str(cat.names[i]), str(cat.names[j]),
                                    jd0 + fr_tca, miss, speed))
    events.sort(key=lambda e: e.tca_jd)
    stats.events = len(events)
    return events, companions


def write_csv(events: list[PairEvent], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["tca_utc", "norad_a", "name_a", "norad_b", "name_b",
                    "miss_km", "rel_speed_kms"])
        for e in events:
            w.writerow([e.tca.isoformat(timespec="milliseconds"), e.norad_a, e.name_a,
                        e.norad_b, e.name_b, f"{e.miss_km:.4f}", f"{e.rel_speed_kms:.4f}"])


def companions_path(events_csv: str | Path) -> Path:
    """Where the companion pairs go: next to the events, "_companions" added."""
    path = Path(events_csv)
    return path.with_name(path.stem + "_companions.csv")


def write_companions(cat: Catalog, companions: np.ndarray, path: str | Path) -> None:
    """Save the companion pairs (index pairs into cat) as NORAD ids and names."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["norad_a", "name_a", "norad_b", "name_b"])
        for i, j in companions.tolist():
            w.writerow([int(cat.norad_ids[i]), cat.names[i], int(cat.norad_ids[j]), cat.names[j]])


def with_progress(chunks: Iterable[Chunk], total_steps: int) -> Iterator[Chunk]:
    """Pass the chunks through, printing how far we are on stderr."""
    t0 = time.perf_counter()
    for chunk in chunks:
        yield chunk
        done = chunk.start_index + chunk.r.shape[1]
        elapsed = time.perf_counter() - t0
        eta = elapsed / done * (total_steps - done)
        print(f"\r  {done:,}/{total_steps:,} steps, {elapsed:.0f} s, ~{eta:.0f} s left ",
              end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--km", type=float, default=10.0, help="distance threshold (default 10)")
    p.add_argument("--start", type=parse_utc, default=None,
                   help="window start, ISO UTC like 2026-11-27T13:00 (default: now)")
    p.add_argument("--days", type=float, default=7.0)
    p.add_argument("--step", type=float, default=DEFAULT_STEP_S,
                   help=f"time step in seconds (default {DEFAULT_STEP_S:g})")
    p.add_argument("--chunk-steps", type=int, default=360)
    p.add_argument("--catalog", default=str(DEFAULT_PATH))
    p.add_argument("--csv", default=str(DEFAULT_CSV), help="where to save all events")
    p.add_argument("--top", type=int, default=20, help="closest events to print")
    args = p.parse_args(argv)

    cat = load_catalog(args.catalog)
    start_jd = args.start if args.start is not None else now_jd()
    n = len(cat)
    print(f"{n:,} objects, {n * (n - 1) // 2:,} pairs")
    # Rounded to the second: a float Julian date is off by a few microseconds.
    start_dt = (jd_to_datetime(start_jd) + timedelta(milliseconds=500)).replace(microsecond=0)
    print(f"Window: {start_dt:%Y-%m-%d %H:%M:%S} UTC + {args.days:g} days, "
          f"step {args.step:g} s, threshold {args.km:g} km")

    stats = Stats()
    total_steps = len(time_grid(start_jd, args.days, args.step)[1])
    chunks = with_progress(
        propagate_chunks(cat.sats, start_jd, args.days, args.step, args.chunk_steps),
        total_steps)
    t0 = time.perf_counter()
    events, companions = screen_all(cat, args.km, start_jd, args.days, args.step,
                                    args.chunk_steps, stats, chunks=chunks)
    elapsed = time.perf_counter() - t0

    print(f"\nFunnel: {stats.close:,} close samples -> {stats.minima:,} minima "
          f"-> {stats.candidates:,} candidates -> {stats.events:,} events "
          f"({elapsed:.0f} s)")
    pairs = {(e.index_a, e.index_b) for e in events}
    print(f"{len(events):,} events between {len(pairs):,} pairs; "
          f"{len(companions):,} companion pairs (always within {args.km:g} km)")

    write_csv(events, args.csv)
    write_companions(cat, companions, companions_path(args.csv))
    print(f"All events saved to {args.csv}, companions to {companions_path(args.csv)}\n")

    closest = sorted(events, key=lambda e: e.miss_km)[:args.top]
    if closest:
        print(f"{'TCA (UTC)':<19} {'NORAD':>7} {'Name':<20} {'NORAD':>7} {'Name':<20} "
              f"{'Miss km':>8} {'v rel':>6}")
        for e in closest:
            print(f"{e.tca:%Y-%m-%d %H:%M:%S} {e.norad_a:>7} {e.name_a[:20]:<20} "
                  f"{e.norad_b:>7} {e.name_b[:20]:<20} {e.miss_km:>8.3f} {e.rel_speed_kms:>6.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
