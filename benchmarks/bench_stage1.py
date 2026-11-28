"""Stage 1 benchmark: catalog loading, vectorized propagation, naive loop, memory.

Run from the repository root (with the venv active):

    python -m benchmarks.bench_stage1
    python -m benchmarks.bench_stage1 --chunk-steps 720 --sample 200

It prints a Markdown table that can be pasted into the README.
Numbers depend on the machine: always report CPU and versions with them.
"""

import argparse
import json
import platform
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import sgp4
from sgp4 import omm
from sgp4.api import Satrec, SatrecArray, accelerated

from screener.catalog import DEFAULT_PATH, SGP4_MAX_SATNUM, load_catalog, now_jd
from screener.propagate import propagate_chunks, time_grid

MB = 1e6  # decimal megabytes, so that 4.1e9 bytes reads as 4,100 MB


# ---------------------------------------------------------------------------
# 1. Catalog loading
# ---------------------------------------------------------------------------

def bench_load(path: Path, repeats: int) -> tuple[list[float], object]:
    """Time load_catalog `repeats` times; return all timings and the last catalog."""
    timings = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        cat = load_catalog(path)
        timings.append(time.perf_counter() - t0)
    return timings, cat


# ---------------------------------------------------------------------------
# 2. Vectorized propagation (the real code path)
# ---------------------------------------------------------------------------

def bench_vectorized(sats: SatrecArray, start_jd: float, days: float,
                     step_s: float, chunk_steps: int) -> dict:
    """Consume propagate_chunks and time each chunk separately.

    The clock runs only while the generator computes the next chunk:
    our own bookkeeping between chunks is excluded.
    """
    chunk_times = []
    chunk_sizes = []
    n_steps = 0
    n_errors = 0
    gen = propagate_chunks(sats, start_jd, days, step_s, chunk_steps)
    while True:
        t0 = time.perf_counter()
        chunk = next(gen, None)
        dt = time.perf_counter() - t0
        if chunk is None:
            break
        chunk_times.append(dt)
        chunk_sizes.append(chunk.jd.size)
        n_steps += chunk.jd.size
        n_errors += int(np.count_nonzero(chunk.errors))
        del chunk  # drop our reference so the memory can be reused
    return {"chunk_times": chunk_times, "chunk_sizes": chunk_sizes, "n_steps": n_steps, "n_errors": n_errors}


# ---------------------------------------------------------------------------
# 3. Naive Python loop on a random sample, extrapolated
# ---------------------------------------------------------------------------

def sample_satrecs(path: Path, k: int, seed: int) -> list[Satrec]:
    """Build k individual Satrec objects, chosen at random from the catalog.

    The Catalog only keeps a SatrecArray (which cannot be indexed), so we
    rebuild single records here with the same rules as load_catalog.
    """
    with open(path, encoding="utf-8") as f:
        records = json.load(f)
    rng = np.random.default_rng(seed)
    sats = []
    for i in rng.permutation(len(records)):
        rec = records[i]
        try:
            if int(rec["NORAD_CAT_ID"]) > SGP4_MAX_SATNUM:
                rec = {**rec, "NORAD_CAT_ID": 0}
            sat = Satrec()
            omm.initialize(sat, rec)
        except (KeyError, ValueError, TypeError):
            continue
        if sat.error == 0:
            sats.append(sat)
        if len(sats) == k:
            break
    return sats


def naive_propagate(sats: list[Satrec], jd0: float, fr: np.ndarray) -> np.ndarray:
    """What you would write without vectorization: one sgp4 call per (sat, time)."""
    r = np.empty((len(sats), len(fr), 3))
    for i, sat in enumerate(sats):
        for j, f in enumerate(fr):
            e, pos, _vel = sat.sgp4(jd0, f)
            r[i, j] = pos if e == 0 else (np.nan, np.nan, np.nan)
    return r


def bench_naive(sats: list[Satrec], start_jd: float, days: float,
                step_s: float) -> dict:
    """Time the naive loop on the sample and check it matches the vectorized result."""
    jd0, fr = time_grid(start_jd, days, step_s)

    t0 = time.perf_counter()
    r_naive = naive_propagate(sats, jd0, fr)
    elapsed = time.perf_counter() - t0

    # Same sample, vectorized: the two methods must give the same numbers.
    errors, r_vec, _v = SatrecArray(sats).sgp4(np.full_like(fr, jd0), fr)
    r_vec[errors != 0] = np.nan
    same_nan = np.array_equal(np.isnan(r_naive), np.isnan(r_vec))
    max_diff_km = float(np.nanmax(np.abs(r_naive - r_vec))) if same_nan else float("nan")

    return {
        "elapsed": elapsed,
        "calls": len(sats) * len(fr),
        "same_nan": same_nan,
        "max_diff_km": max_diff_km,
    }


# ---------------------------------------------------------------------------
# 4. Peak memory (separate pass: tracing slows allocations down)
# ---------------------------------------------------------------------------

def bench_memory(sats: SatrecArray, start_jd: float, days: float,
                 step_s: float, chunk_steps: int) -> int:
    """Peak bytes allocated by Python and NumPy while propagating everything."""
    tracemalloc.start()
    tracemalloc.reset_peak()
    base, _ = tracemalloc.get_traced_memory()
    for chunk in propagate_chunks(sats, start_jd, days, step_s, chunk_steps):
        del chunk
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak - base


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def fmt_s(seconds: float) -> str:
    if seconds < 1:
        return f"{seconds * 1000:.1f} ms"
    if seconds < 120:
        return f"{seconds:.2f} s"
    return f"{seconds / 60:.1f} min"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--path", type=Path, default=DEFAULT_PATH)
    p.add_argument("--days", type=float, default=7.0)
    p.add_argument("--step", type=float, default=60.0, help="time step in seconds")
    p.add_argument("--chunk-steps", type=int, default=360)
    p.add_argument("--sample", type=int, default=100,
                   help="satellites used for the naive loop")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--load-repeats", type=int, default=3)
    args = p.parse_args(argv)

    def say(msg: str) -> None:  # progress goes to stderr, the table to stdout
        print(msg, file=sys.stderr, flush=True)

    say("1/4 loading catalog...")
    load_times, cat = bench_load(args.path, args.load_repeats)
    n = len(cat)
    start_jd = now_jd()  # fixed once: every pass propagates the same interval
    _, fr = time_grid(start_jd, args.days, args.step)
    n_steps = len(fr)

    # Warm-up: the first call pays one-time costs (code and data not yet in
    # CPU caches, memory pages not yet mapped). We do not want to time those.
    cat.sats.sgp4(np.full(2, np.floor(start_jd)), fr[:2])

    say(f"2/4 vectorized propagation: {n} objects x {n_steps} steps...")
    vec = bench_vectorized(cat.sats, start_jd, args.days, args.step, args.chunk_steps)
    vec_total = sum(vec["chunk_times"])
    # Per-chunk statistics only on full chunks: the last one is usually
    # shorter (10081 = 28 x 360 + 1) and would distort min and mean.
    ct = [t for t, size in zip(vec["chunk_times"], vec["chunk_sizes"])
          if size == args.chunk_steps] or vec["chunk_times"]

    say(f"3/4 naive loop on {args.sample} random objects...")
    sample = sample_satrecs(args.path, args.sample, args.seed)
    naive = bench_naive(sample, start_jd, args.days, args.step)
    per_call = naive["elapsed"] / naive["calls"]
    naive_full = per_call * n * n_steps  # extrapolated to the whole catalog
    speedup = naive_full / vec_total

    say("4/4 peak memory...")
    peak = bench_memory(cat.sats, start_jd, args.days, args.step, args.chunk_steps)
    all_at_once = n * n_steps * 3 * 8 * 2  # positions + velocities, float64

    points = n * n_steps
    print()
    print(f"Machine: {platform.processor() or platform.machine()} | "
          f"{platform.system()} {platform.release()}")
    print(f"Python {platform.python_version()}, numpy {np.__version__}, "
          f"sgp4 {sgp4.__version__} (C accelerated: {accelerated})")
    print(f"Catalog: {cat.n_read} records, {n} valid | grid: {args.days:g} days "
          f"at {args.step:g} s = {n_steps} steps | chunk: {args.chunk_steps} steps")
    print()
    print("| Measure | Result |")
    print("|---|---|")
    print(f"| Catalog load (best / median of {len(load_times)}) | "
          f"{fmt_s(min(load_times))} / {fmt_s(statistics.median(load_times))} |")
    print(f"| Vectorized propagation, total | {fmt_s(vec_total)} "
          f"({points / 1e6:.0f} M positions) |")
    print(f"| Per chunk ({len(ct)} full chunks of {args.chunk_steps} steps): mean / min / max | "
          f"{fmt_s(statistics.mean(ct))} / {fmt_s(min(ct))} / {fmt_s(max(ct))} |")
    print(f"| Throughput, vectorized | {points / vec_total / 1e6:.1f} M positions/s "
          f"({vec_total / points * 1e9:.0f} ns each) |")
    print(f"| Naive loop, measured on {len(sample)} objects | "
          f"{fmt_s(naive['elapsed'])} ({per_call * 1e9:.0f} ns per call) |")
    print(f"| Naive loop, extrapolated to {n} objects | {fmt_s(naive_full)} |")
    print(f"| **Speedup of vectorization** | **{speedup:.1f}x** |")
    print(f"| Peak memory during propagation | {peak / MB:,.0f} MB |")
    print(f"| Memory if computed all at once | {all_at_once / MB:,.0f} MB |")
    print(f"| SGP4 error points | {vec['n_errors']:,} "
          f"({vec['n_errors'] / points:.3%}) |")
    print()
    check = "OK" if naive["same_nan"] else "MISMATCH in failed points"
    print(f"Naive vs vectorized on the sample: {check}, "
          f"max difference {naive['max_diff_km'] * 1000:.3g} m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
