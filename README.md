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
| 2 | One satellite against the whole catalog | Done |
| 3 | All against all, with filters and spatial structures | Next |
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

## How it works (stage 2): one target against the catalog

`screener/one_vs_all.py` finds every object that passes within X km of a
chosen target over the 7 days, with the time of closest approach (TCA), the
miss distance and the relative speed. It is a funnel: each level is cheap and
only passes on what the next, more expensive level needs to look at.

| Level | What it does | ISS, X = 10 km, 7 days |
|---|---|---|
| 1 | Distance from the target to every object at every sample, with NumPy broadcasting (`r - r[target]`) | 170,681,411 distances |
| 2 | Local minima of the sampled distance under a padded threshold | 138,073 minima |
| 3 | Quadratic interpolation of the relative position around each minimum, vectorized | 52 candidates |
| 4 | Exact refinement: SGP4 on the single pair, bisection on the range rate | **11 events** |

The whole run takes about 75 s on my PC, almost all of it propagation.

### Design notes

- **The sampling problem.** Two LEO objects can cross at up to ~15 km/s, so
  with one sample every 60 s the nearest sample can be hundreds of km away
  from the true minimum. Near the encounter the relative motion is almost a
  straight line, so the sampled distance is at most `d_min + v * step / 2`.
  Level 2 therefore keeps minima under `X + v_max * step / 2`, with
  `v_max = 22 km/s` (two objects head-on, each below escape velocity):
  660 km at a 60 s step. A filter must be conservative: false positives are
  removed later, missed events are lost for good. On real data the largest
  gap measured between sampled and true minimum was 380 km.
- **Interpolation.** A parabola through the three relative positions around
  each minimum, minimized with a few Newton steps, estimates the miss
  distance within 10 m (measured against the exact value). This drops
  99.96% of the level 2 minima without calling SGP4 again.
- **Refinement.** The minimum is where the range rate `r_rel . v_rel`
  changes sign from negative to positive. Bisection on it, with SGP4
  positions and velocities of the two objects, finds the TCA to well under a
  millisecond.
- **Chunk and window edges.** The last two columns of each chunk are carried
  over to the next one, so a minimum on a chunk boundary is found exactly
  once; the window is padded with infinite distances, so an approach still
  in progress at the start or end is reported at the edge.
- **Companions.** ISS modules and docked spacecraft (Soyuz, Progress,
  Dragon) are separate catalog objects that stay within metres of the
  target. Objects that never go beyond the threshold are listed apart as
  companions instead of producing hundreds of meaningless "events".

### Validation

The same day screened with a 60 s step and with a 5 s step (12 times denser)
gives the same 28 events under 30 km, with miss distances differing by less
than a millimetre: the coarse step loses nothing. The tests
(`tests/test_one_vs_all.py`) cover synthetic straight-line flybys with a
known answer (including one exactly between two samples, which is missed
without the padding), chunk and window edges, failed SGP4 points,
companions, and the comparison against a fine step on real orbits.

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
python -m screener.one_vs_all 25544 --km 10   # close approaches to the ISS
python -m pytest                     # run the tests
```

## Data and CelesTrak usage policy

Orbital data comes from [CelesTrak](https://celestrak.org), maintained by
Dr. T.S. Kelso. CelesTrak asks clients not to download the same data more than
once every 2 hours, since it only updates a few times a day. The downloader
enforces this with a local cache; `--force` bypasses it and should be used
sparingly. The catalog file is not committed to the repository.
