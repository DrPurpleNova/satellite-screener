"""Screen one target satellite against the whole catalog.

The search is a funnel, each level cheap enough to run on what the previous
level let through:

1. Sampled distances from the target to every object (NumPy broadcasting).
2. Local minima of those distances below a padded threshold, so that a close
   approach falling between two samples is never lost.
3. Quadratic interpolation of the relative position around each minimum,
   vectorized over all candidates, to estimate the true miss distance.
4. Exact refinement of the few survivors: SGP4 on the single pair and
   Newton's method on the range rate, giving TCA, miss distance and relative speed.

Objects that never get farther than the threshold (modules and spacecraft
docked to the target share its orbit) are reported apart as companions:
they are not close approaches.

Usage:
    python -m screener.one_vs_all 25544 --km 10
"""

import argparse
import time
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
from sgp4.api import Satrec

from screener.catalog import DEFAULT_PATH, Catalog, load_catalog, now_jd
from screener.propagate import Chunk, propagate_chunks, time_grid

# Nothing orbiting Earth moves faster than escape velocity (~11 km/s at the
# lowest altitudes), so two objects meeting head-on stay below ~22 km/s.
MAX_REL_SPEED_KMS = 22.0
# Measured interpolation error is ~10 m: 1 km is a very safe margin.
INTERP_MARGIN_KM = 1.0
NEWTON_STEPS = 4
# Level 4 stops when the TCA moves by less than a microsecond (at 15 km/s
# that is 1.5 cm). Newton needs 3-5 steps; the limit only guards against
# the rare case where it keeps falling back to bisection.
TOLERANCE_S = 1e-6
MAX_ITERATIONS = 60
SECONDS_PER_DAY = 86400.0

J2000_JD = 2451545.0
J2000 = datetime(2000, 1, 1, 12, tzinfo=timezone.utc)


@dataclass
class Event:
    """One close approach between the target and another object."""

    index: int            # position of the other object in the catalog
    norad_id: int
    name: str
    tca_jd: float         # time of closest approach, Julian date (UTC)
    miss_km: float        # distance at TCA
    rel_speed_kms: float  # relative speed at TCA

    @property
    def tca(self) -> datetime:
        return jd_to_datetime(self.tca_jd)


@dataclass
class Stats:
    """How many cases survived each level of the funnel."""

    distances: int = 0    # level 1: sampled (object, time) distances
    minima: int = 0       # level 2: local minima under the padded threshold
    candidates: int = 0   # level 3: interpolated miss under threshold + margin
    events: int = 0       # level 4: exact miss under threshold
    companions: int = 0   # objects always within the threshold


def jd_to_datetime(jd: float) -> datetime:
    return J2000 + timedelta(days=jd - J2000_JD)


def dot(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Row-wise dot product of two (m, 3) arrays."""
    return (x * y).sum(axis=1)


def quadratic_min(p_prev: np.ndarray, p0: np.ndarray, p_next: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit P(tau) = a + b*tau + c*tau**2 through three relative positions.

    p_prev, p0, p_next have shape (m, 3) and are the samples at tau = -1, 0, 1
    (tau is measured in time steps). Returns (tau, miss): where |P| is
    smallest in [-1, 1] and how small it is. NaN in, NaN out.
    """
    a = p0
    b = (p_next - p_prev) / 2
    c = (p_next + p_prev) / 2 - p0

    with np.errstate(invalid="ignore", divide="ignore"):
        # Start from the straight-line answer (c = 0), then Newton steps on
        # g(tau) = P . P', which is zero where the distance stops shrinking.
        tau = np.clip(-dot(a, b) / dot(b, b), -1.0, 1.0)
        for _ in range(NEWTON_STEPS):
            t = tau[:, None]
            p = a + b * t + c * t**2
            dp = b + 2 * c * t
            g = dot(p, dp)
            dg = dot(dp, dp) + 2 * dot(p, c)
            tau = np.clip(tau - g / dg, -1.0, 1.0)

    t = tau[:, None]
    miss = np.linalg.norm(a + b * t + c * t**2, axis=1)
    return tau, miss


def find_candidates(
    chunks: Iterable[Chunk],
    target: int,
    threshold_km: float,
    step_s: float,
    max_rel_speed_kms: float = MAX_REL_SPEED_KMS,
    stats: Stats | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Levels 1-3. Return (objects, steps, companions).

    objects, steps: catalog index of each candidate and the time-grid index
    of the sample closest to its minimum. companions: catalog indices of the
    objects whose sampled distance never exceeds threshold_km.
    """
    stats = stats if stats is not None else Stats()
    # Worst case gap between the true minimum and the nearest sample (half a
    # step away) at the highest possible relative speed.
    limit_km = threshold_km + max_rel_speed_kms * step_s / 2
    keep_km = threshold_km + INTERP_MARGIN_KM

    found_obj: list[np.ndarray] = []
    found_step: list[np.ndarray] = []

    def scan(d: np.ndarray, rel: np.ndarray, first_step: int) -> None:
        """Check the inner columns of d (each one needs both neighbours).
        first_step is the time-grid index of column 0."""
        mid = d[:, 1:-1]
        is_min = (mid < d[:, :-2]) & (mid <= d[:, 2:]) & (mid < limit_km)
        obj, col = np.nonzero(is_min)
        col += 1  # back to column numbers of d
        stats.minima += len(obj)

        _, miss = quadratic_min(rel[obj, col - 1], rel[obj, col], rel[obj, col + 1])
        # NaN = a neighbour is missing (edge of the window): keep, to be safe.
        keep = ~(miss >= keep_km)
        found_obj.append(obj[keep])
        found_step.append(first_step + col[keep])

    prev_d = prev_rel = None  # last 2 columns of the previous chunk
    max_d = None              # largest sampled distance of each object so far
    end = 0
    for chunk in chunks:
        # (n, t, 3) minus (t, 3): broadcasting repeats the target n times.
        rel = chunk.r - chunk.r[target]
        rel[target] = np.nan  # the target is not a neighbour of itself
        d = np.linalg.norm(rel, axis=2)  # (n, t)
        stats.distances += d.size
        # fmax ignores NaN (a failed point says nothing about the distance).
        chunk_max = np.fmax.reduce(d, axis=1)
        max_d = chunk_max if max_d is None else np.fmax(max_d, chunk_max)

        if prev_d is None:
            # +inf before the first sample, so it can count as a minimum.
            n = d.shape[0]
            prev_d = np.full((n, 1), np.inf)
            prev_rel = np.full((n, 1, 3), np.nan)

        first_step = chunk.start_index - prev_d.shape[1]
        d = np.concatenate([prev_d, d], axis=1)
        rel = np.concatenate([prev_rel, rel], axis=1)
        scan(d, rel, first_step)

        # copy(): a slice would keep the whole chunk alive in memory.
        prev_d = d[:, -2:].copy()
        prev_rel = rel[:, -2:].copy()
        end = chunk.start_index + chunk.r.shape[1]
        del d, rel

    if prev_d is not None:
        # +inf after the last sample: judge the last column too.
        n = prev_d.shape[0]
        d = np.concatenate([prev_d, np.full((n, 1), np.inf)], axis=1)
        rel = np.concatenate([prev_rel, np.full((n, 1, 3), np.nan)], axis=1)
        scan(d, rel, end - 2)

    objects = np.concatenate(found_obj) if found_obj else np.empty(0, dtype=np.intp)
    steps = np.concatenate(found_step) if found_step else np.empty(0, dtype=np.intp)
    if max_d is None:
        companions = np.empty(0, dtype=np.intp)
    else:
        companions = np.nonzero(max_d <= threshold_km)[0]  # NaN: never True
        # A companion "approaches" at every wobble of its sampled distance:
        # those are not events, so drop them here.
        keep = ~np.isin(objects, companions)
        objects, steps = objects[keep], steps[keep]
    stats.candidates = len(objects)
    stats.companions = len(companions)
    return objects, steps, companions


def refine(
    target: Satrec, other: Satrec, jd0: float, fr_lo: float, fr_hi: float
) -> tuple[float, float, float] | None:
    """Level 4: exact closest approach of one pair in [fr_lo, fr_hi].

    Times are day fractions added to jd0, as in propagate.time_grid.
    Returns (fr_tca, miss_km, rel_speed_kms), or None if SGP4 fails.

    The minimum is where the range rate g(t) = r . v crosses zero. Newton's
    method finds it in a few steps; the bracket [lo, hi] (g < 0 on the left,
    g > 0 on the right) is kept as a safety net: a Newton step that would
    leave it is replaced by a bisection step.
    """

    def state(fr: float) -> tuple[np.ndarray, np.ndarray] | None:
        e1, r1, v1 = other.sgp4(jd0, fr)
        e2, r2, v2 = target.sgp4(jd0, fr)
        if e1 or e2:
            return None
        return np.subtract(r1, r2), np.subtract(v1, v2)

    def done(fr: float, s: tuple[np.ndarray, np.ndarray]) -> tuple[float, float, float]:
        r, v = s
        return fr, float(np.linalg.norm(r)), float(np.linalg.norm(v))

    lo, hi = fr_lo, fr_hi
    s_lo, s_hi = state(lo), state(hi)
    if s_lo is None or s_hi is None:
        return None
    # Range rate r . v: negative while approaching, positive while receding.
    if np.dot(*s_lo) >= 0:  # already receding: minimum at the left end
        return done(lo, s_lo)
    if np.dot(*s_hi) <= 0:  # still approaching: minimum at the right end
        return done(hi, s_hi)

    fr = (lo + hi) / 2
    for _ in range(MAX_ITERATIONS):
        s = state(fr)
        if s is None:
            return None
        r, v = s
        g = np.dot(r, v)
        # Shrink the bracket: the zero is on the side where g changes sign.
        if g < 0:
            lo = fr
        else:
            hi = fr
        # Newton: g'(t) = v . v + r . a, and the relative acceleration a is
        # tiny for two nearby objects, so g' ~ v . v (in km^2/s^2).
        step_s = -g / np.dot(v, v)
        new_fr = fr + step_s / SECONDS_PER_DAY
        if not lo < new_fr < hi:
            new_fr = (lo + hi) / 2  # Newton jumped out: bisect instead
        if abs(new_fr - fr) * SECONDS_PER_DAY < TOLERANCE_S:
            fr = new_fr
            break
        fr = new_fr
    s = state(fr)
    return None if s is None else done(fr, s)


def screen_target(
    cat: Catalog,
    target: int,
    threshold_km: float,
    start_jd: float,
    days: float = 7.0,
    step_s: float = 60.0,
    chunk_steps: int = 360,
    stats: Stats | None = None,
) -> tuple[list[Event], np.ndarray]:
    """Close approaches to cat[target] under threshold_km, sorted by TCA,
    and the catalog indices of its companions (see find_candidates)."""
    stats = stats if stats is not None else Stats()
    chunks = propagate_chunks(cat.sats, start_jd, days, step_s, chunk_steps)
    objects, steps, companions = find_candidates(chunks, target, threshold_km, step_s, stats=stats)

    jd0, fr = time_grid(start_jd, days, step_s)
    last = len(fr) - 1
    events = []
    for obj, k in zip(objects.tolist(), steps.tolist()):
        # The true minimum lies between the two neighbouring samples.
        result = refine(cat.satrecs[target], cat.satrecs[obj], jd0,
                        fr[max(k - 1, 0)], fr[min(k + 1, last)])
        if result is None:
            continue
        fr_tca, miss, speed = result
        if miss <= threshold_km:
            events.append(Event(obj, int(cat.norad_ids[obj]), str(cat.names[obj]),
                                jd0 + fr_tca, miss, speed))
    events.sort(key=lambda e: e.tca_jd)
    stats.events = len(events)
    return events, companions


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("norad_id", type=int, help="catalog number of the target (ISS = 25544)")
    p.add_argument("--km", type=float, default=10.0, help="distance threshold (default 10)")
    p.add_argument("--days", type=float, default=7.0)
    p.add_argument("--step", type=float, default=60.0, help="time step in seconds")
    p.add_argument("--chunk-steps", type=int, default=360)
    p.add_argument("--catalog", default=str(DEFAULT_PATH))
    args = p.parse_args(argv)

    cat = load_catalog(args.catalog)
    where = np.nonzero(cat.norad_ids == args.norad_id)[0]
    if len(where) == 0:
        p.error(f"NORAD {args.norad_id} is not in {args.catalog}")
    target = int(where[0])

    start_jd = now_jd()
    print(f"Target: {cat.names[target]} ({args.norad_id}), {len(cat)} objects")
    print(f"Window: {jd_to_datetime(start_jd):%Y-%m-%d %H:%M} UTC + {args.days:g} days, "
          f"step {args.step:g} s, threshold {args.km:g} km")

    stats = Stats()
    t0 = time.perf_counter()
    events, companions = screen_target(cat, target, args.km, start_jd, args.days, args.step,
                           args.chunk_steps, stats)
    elapsed = time.perf_counter() - t0

    print(f"\nFunnel: {stats.distances:,} distances -> {stats.minima:,} minima "
          f"-> {stats.candidates:,} candidates -> {stats.events:,} events "
          f"({elapsed:.1f} s)\n")
    if len(companions):
        names = ", ".join(f"{cat.names[i]} ({cat.norad_ids[i]})" for i in companions)
        print(f"Companions, always within {args.km:g} km (e.g. docked): {names}\n")
    if events:
        print(f"{'TCA (UTC)':<23} {'NORAD':>7}  {'Name':<24} {'Miss km':>8} {'v rel km/s':>10}")
        for e in events:
            print(f"{e.tca:%Y-%m-%d %H:%M:%S.%f}"[:23] + f" {e.norad_id:>7}  {e.name[:24]:<24} "
                  f"{e.miss_km:>8.3f} {e.rel_speed_kms:>10.3f}")
    else:
        print("No close approaches.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
