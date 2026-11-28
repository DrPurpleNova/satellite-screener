# Satellite Screener

Find close approaches between Earth satellites over the next 7 days, starting
from the public [CelesTrak](https://celestrak.org) catalog of active objects
(~17,000 of them).

The obvious approach compares every pair of satellites at every time step:
about 143 million pairs times 10,000 steps. The goal of this project is to get
the same answer without doing that, using orbital filters, spatial data
structures and vectorized NumPy, and to measure how much each idea helps.

> Personal learning project, built step by step during my first year of a
> bachelor's degree in Artificial Intelligence.

## Roadmap

| Stage | Goal | Status |
|---|---|---|
| 1 | Catalog to future positions: load OMM data, propagate with SGP4 | Done |
| 2 | One satellite against the whole catalog | Next |
| 3 | All against all, with filters and spatial structures | Planned |
| 4 | Validation against CelesTrak SOCRATES, benchmarks | Planned |

## How it works (stage 1)

1. **Download** the active catalog as OMM JSON (`screener/download.py`), with
   a local cache that respects CelesTrak's usage policy (see below).
2. **Load** each record into an SGP4 satellite record (`screener/catalog.py`).
   Invalid records are skipped and reported, never silently dropped.
3. **Propagate** every satellite over a fixed time grid, 7 days at 60 s steps
   (`screener/propagate.py`). Positions are in the TEME frame, in km.

### Design notes

- **Vectorization.** `SatrecArray.sgp4` computes all satellites at all times
  in one call into compiled C code, instead of one Python call per
  (satellite, time) pair. This removes the interpreter overhead, which is
  bigger than the cost of the SGP4 math itself (see the benchmark).
- **Chunking.** All positions for 7 days would take about 8 GB (positions and
  velocities in float64). `propagate_chunks` is a generator that yields a few
  hours at a time, so only one chunk (~300 MB with 360 steps) is in memory at
  once. The benchmark caught a bug here: the generator kept the previous chunk
  alive while computing the next one, doubling the peak. A regression test
  now checks it.
- **Time precision.** The time grid is a whole Julian day plus small day
  fractions, kept separate so float64 does not lose precision when adding
  many small steps.
- **Failed points.** When SGP4 reports an error (for example a decayed
  orbit), the position is set to NaN so it can never be mistaken for a real
  position.
- **6-digit catalog numbers.** Since July 2026 CelesTrak assigns catalog
  numbers above the 5-character TLE limit. The loader keeps the real id from
  the record and gives SGP4 a placeholder, since that number does not affect
  propagation.

## Benchmark

`benchmarks/bench_stage1.py` measures catalog loading, full propagation
(total and per chunk), a naive Python loop on a random sample extrapolated to
the whole catalog, and peak memory with `tracemalloc`. It also checks that
the naive and vectorized results are identical.

Results on my PC (AMD Zen 4 CPU, Windows 11, Python 3.14.6, numpy 2.5.4,
sgp4 2.27 with the C extension). 16,931 objects, 7 days at 60 s = 10,081
steps, chunks of 360 steps:

| Measure | Result |
|---|---|
| Catalog load (best / median of 3) | 308 ms / 341 ms |
| Vectorized propagation, total | 50.3 s (171 M positions) |
| Per chunk (28 full chunks): mean / min / max | 1.80 s / 1.75 s / 1.91 s |
| Throughput, vectorized | 3.4 M positions/s (295 ns each) |
| Naive loop, extrapolated to the whole catalog | 3.6 min (1,265 ns per call) |
| **Speedup of vectorization** | **4.3x** |
| Peak memory during propagation | PEAK_MB |
| Memory if computed all at once | 8,193 MB |
| SGP4 error points | 18,170 (0.011%) |

Naive and vectorized results match exactly (max difference 0 m).

Vectorization gives a solid but limited gain: each SGP4 evaluation costs about
300 ns of real computation, which no amount of vectorization removes. The big
gains have to come from computing fewer positions and comparing fewer pairs,
which is the subject of stages 3 and 4.

## Installation

Requires Python 3.10 or newer.

```bash
git clone https://github.com/DrPurpleNova/satellite-screener.git
cd satellite-screener
python -m venv .venv
.venv\Scripts\activate        # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python -m screener.download          # get data/active.json (only if older than 2 h)
python -m screener.catalog           # load it and print a summary
python -m benchmarks.bench_stage1    # run the stage 1 benchmark (~5 min)
python -m pytest                     # run the tests
```

## Data and CelesTrak usage policy

Orbital data comes from [CelesTrak](https://celestrak.org), maintained by
Dr. T.S. Kelso. CelesTrak asks clients not to download the same data more than
once every 2 hours, since it only updates a few times a day. The downloader
enforces this with a local cache; `--force` bypasses it and should be used
sparingly. The catalog file is not committed to the repository.
