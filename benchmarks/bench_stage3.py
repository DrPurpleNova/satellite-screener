"""Stage 3 benchmark: all-vs-all screening against the naive all-pairs approach.

Run from the repository root (with the venv active):

    python -m benchmarks.bench_stage3              # 7 days: ~30 min
    python -m benchmarks.bench_stage3 --days 1     # quick run

It prints a Markdown table that can be pasted into the README.
Numbers depend on the machine: always report CPU and versions with them.
"""

import argparse
import platform
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import sgp4

from screener.all_vs_all import (
    DEFAULT_STEP_S,
    Stats,
    close_pairs,
    find_pair_candidates,
    screen_all,
)
from screener.catalog import DEFAULT_PATH, load_catalog, now_jd
from screener.one_vs_all import MAX_REL_SPEED_KMS, refine
from screener.propagate import propagate_chunks, time_grid

MB = 1e6


# ---------------------------------------------------------------------------
# 1. The naive approach: every pair at one time step, extrapolated
# ---------------------------------------------------------------------------

def naive_pairs(x: np.ndarray, cell_km: float, block: int = 512) -> tuple[int, float]:
    """Distance between every pair of points, in blocks of rows (the whole
    n x n matrix would not fit in memory). Returns (pairs closer than
    cell_km, seconds)."""
    x = x[np.isfinite(x).all(axis=1)]
    t0 = time.perf_counter()
    close = 0
    for i in range(0, len(x), block):
        # Only the columns after the block's rows: each pair once.
        d = np.linalg.norm(x[i:i + block, None, :] - x[None, i:, :], axis=2)
        close += int(np.count_nonzero(np.triu(d < cell_km, k=1)))
    return close, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# 2. The pipeline, level by level
# ---------------------------------------------------------------------------

class TimedChunks:
    """Wraps propagate_chunks: times only the propagation (the time spent
    inside the generator) and records each object's min/max radius, which
    gives the perigee/apogee filter for free."""

    def __init__(self, gen):
        self.gen = gen
        self.seconds = 0.0
        self.bookkeeping = 0.0  # radius min/max: not part of the pipeline
        self.r_min = None
        self.r_max = None

    def __iter__(self):
        while True:
            t0 = time.perf_counter()
            chunk = next(self.gen, None)
            self.seconds += time.perf_counter() - t0
            if chunk is None:
                return
            t0 = time.perf_counter()
            radius = np.linalg.norm(chunk.r, axis=2)
            lo, hi = np.fmin.reduce(radius, axis=1), np.fmax.reduce(radius, axis=1)
            self.r_min = lo if self.r_min is None else np.fmin(self.r_min, lo)
            self.r_max = hi if self.r_max is None else np.fmax(self.r_max, hi)
            del radius
            self.bookkeeping += time.perf_counter() - t0
            yield chunk


def shell_filter_pairs(r_min: np.ndarray, r_max: np.ndarray, threshold_km: float) -> int:
    """Pairs whose radial shells [r_min, r_max] overlap within threshold_km.
    Sort by r_min: the partners of object i (after it in that order) are
    the ones with r_min below r_max[i] + threshold, a contiguous range."""
    ok = np.isfinite(r_min) & np.isfinite(r_max)
    order = np.argsort(r_min[ok])
    lo, hi = r_min[ok][order], r_max[ok][order]
    end = np.searchsorted(lo, hi + threshold_km, side="right")
    return int(np.maximum(end - np.arange(len(lo)) - 1, 0).sum())


def bench_pipeline(cat, start_jd, days, step_s, chunk_steps, threshold_km) -> dict:
    stats = Stats()
    chunks = TimedChunks(propagate_chunks(cat.sats, start_jd, days, step_s, chunk_steps))

    t0 = time.perf_counter()
    a, b, steps, companions = find_pair_candidates(
        chunks, len(cat), threshold_km, step_s, stats=stats)
    levels_1_3 = time.perf_counter() - t0 - chunks.seconds - chunks.bookkeeping

    # Level 4, the same loop as screen_all.
    jd0, fr = time_grid(start_jd, days, step_s)
    last = len(fr) - 1
    t0 = time.perf_counter()
    events = 0
    for i, j, k in zip(a.tolist(), b.tolist(), steps.tolist()):
        res = refine(cat.satrecs[i], cat.satrecs[j], jd0,
                     fr[max(k - 1, 0)], fr[min(k + 1, last)])
        events += res is not None and res[1] <= threshold_km
    level_4 = time.perf_counter() - t0
    stats.events = events

    return {"stats": stats, "propagation": chunks.seconds, "levels_1_3": levels_1_3,
            "level_4": level_4, "companions": len(companions),
            "shell_pairs": shell_filter_pairs(chunks.r_min, chunks.r_max, threshold_km)}


# ---------------------------------------------------------------------------
# 3. Peak memory (separate short pass: tracing slows allocations down)
# ---------------------------------------------------------------------------

def bench_memory(cat, start_jd, step_s, chunk_steps, threshold_km) -> int:
    """Peak bytes over two chunks: memory does not grow with the window,
    apart from the candidates (a few MB)."""
    days = 2 * chunk_steps * step_s / 86400
    tracemalloc.start()
    base, _ = tracemalloc.get_traced_memory()
    screen_all(cat, threshold_km, start_jd, days, step_s, chunk_steps)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak - base


def fmt_s(seconds: float) -> str:
    if seconds < 1:
        return f"{seconds * 1000:.1f} ms"
    if seconds < 120:
        return f"{seconds:.1f} s"
    if seconds < 3 * 3600:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.0f} h"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--path", type=Path, default=DEFAULT_PATH)
    p.add_argument("--days", type=float, default=7.0)
    p.add_argument("--step", type=float, default=DEFAULT_STEP_S, help="time step in seconds")
    p.add_argument("--chunk-steps", type=int, default=360)
    p.add_argument("--km", type=float, default=10.0)
    p.add_argument("--naive-step", type=float, default=60.0,
                   help="time step assumed for the naive method (stage 2 used 60 s)")
    p.add_argument("--naive-steps", type=int, default=2,
                   help="time steps timed with the naive all-pairs method")
    p.add_argument("--grid-steps", type=int, default=50,
                   help="time steps timed with the grid alone")
    args = p.parse_args(argv)

    def say(msg: str) -> None:  # progress goes to stderr, the table to stdout
        print(msg, file=sys.stderr, flush=True)

    cat = load_catalog(args.path)
    n = len(cat)
    pairs = n * (n - 1) // 2
    start_jd = now_jd()
    _, fr = time_grid(start_jd, args.days, args.step)
    n_steps = len(fr)
    cell_km = args.km + MAX_REL_SPEED_KMS * args.step / 2

    # Positions at a few steps spread over the first day, for sections 1 and 2.
    sample_fr = fr[np.linspace(0, min(n_steps, int(86400 / args.step)) - 1,
                               max(args.naive_steps, args.grid_steps)).astype(int)]
    errors, r, _v = cat.sats.sgp4(np.full_like(sample_fr, np.floor(start_jd)), sample_fr)
    r[errors != 0] = np.nan
    del _v

    say(f"1/4 naive all-pairs distances at {args.naive_steps} steps...")
    naive = [naive_pairs(r[:, k], cell_km) for k in range(args.naive_steps)]
    naive_step = statistics.mean(s for _, s in naive)
    # The naive method gets the coarser stage 2 step (fewer steps, so it is
    # the most favourable comparison for it): our speedup is not inflated.
    naive_n_steps = len(time_grid(start_jd, args.days, args.naive_step)[1])
    naive_total = naive_step * naive_n_steps

    say(f"2/4 grid alone at {args.grid_steps} steps...")
    grid_times, same = [], True
    for k in range(args.grid_steps):
        t0 = time.perf_counter()
        i, _, _ = close_pairs(r[:, k], cell_km)
        grid_times.append(time.perf_counter() - t0)
        if k < args.naive_steps:
            same &= len(i) == naive[k][0]  # the grid must find the same pairs
    grid_step = statistics.mean(grid_times)
    del r

    say(f"3/4 full pipeline: {n} objects x {n_steps} steps (progress not shown)...")
    res = bench_pipeline(cat, start_jd, args.days, args.step, args.chunk_steps, args.km)
    total = res["propagation"] + res["levels_1_3"] + res["level_4"]
    st = res["stats"]

    say("4/4 peak memory...")
    peak = bench_memory(cat, start_jd, args.step, args.chunk_steps, args.km)

    print()
    print(f"Machine: {platform.processor() or platform.machine()} | "
          f"{platform.system()} {platform.release()}")
    print(f"Python {platform.python_version()}, numpy {np.__version__}, sgp4 {sgp4.__version__}")
    print(f"Catalog: {n:,} objects, {pairs:,} pairs | {args.days:g} days at {args.step:g} s "
          f"= {n_steps:,} steps | threshold {args.km:g} km, grid cell {cell_km:g} km")
    print()
    print("| Measure | Result |")
    print("|---|---|")
    print(f"| Naive: all pairs at one step (mean of {args.naive_steps}) | {fmt_s(naive_step)} |")
    print(f"| Naive: extrapolated to {naive_n_steps:,} steps ({args.naive_step:g} s) "
          f"| {fmt_s(naive_total)} |")
    print(f"| Grid alone, per step (mean of {args.grid_steps}) | {fmt_s(grid_step)} |")
    print(f"| Perigee/apogee filter (not used): pairs kept | {res['shell_pairs']:,} "
          f"({res['shell_pairs'] / pairs:.0%}) |")
    print(f"| Propagation | {fmt_s(res['propagation'])} |")
    print(f"| Levels 1-3 (grid, minima, interpolation) | {fmt_s(res['levels_1_3'])} |")
    print(f"| Level 4 (Newton refinement) | {fmt_s(res['level_4'])} |")
    print(f"| **Total** | **{fmt_s(total)}** |")
    print(f"| **Speedup over naive** | **{naive_total / total:,.0f}x** |")
    print(f"| Peak memory | {peak / MB:,.0f} MB |")
    print()
    print("| Funnel level | Count |")
    print("|---|---|")
    print(f"| All (pair, step) combinations | {pairs * n_steps:,} |")
    print(f"| 1. Close samples found by the grid (< {cell_km:g} km) | {st.close:,} |")
    print(f"| 2. Local minima | {st.minima:,} |")
    print(f"| 3. Candidates after interpolation | {st.candidates:,} |")
    print(f"| 4. **Events under {args.km:g} km** | **{st.events:,}** |")
    print(f"| Companion pairs (always within {args.km:g} km) | {res['companions']:,} |")
    print()
    check = "OK" if same else "MISMATCH"
    print(f"Grid vs naive pair count at {args.naive_steps} steps: {check}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
