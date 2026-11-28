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
| 3 | All against all, with a spatial grid | Done |
| 4 | Validation against CelesTrak SOCRATES, benchmarks | Next |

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
| Peak memory during propagation | 305 MB |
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
| 4 | Exact refinement: SGP4 on the single pair, Newton's method on the range rate | **11 events** |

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
- **Refinement.** The minimum is where the range rate `g = r_rel . v_rel`
  changes sign from negative to positive. Newton's method on it, with
  `g' ~ v_rel . v_rel` (the relative acceleration of two nearby objects is
  tiny), finds the TCA to a microsecond in 3-5 steps; a step that would
  leave the bracket falls back to bisection. Plain bisection, used at
  first, needed ~30 steps: Newton made this level 4x faster (stage 3).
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

## How it works (stage 3): all against all

`screener/all_vs_all.py` screens every pair of the catalog. Checking all
143 million pairs at every step would take many hours, so a **spatial
grid** finds the pairs that are near each other without ever looking at
the ones that are far apart. From there, the stage 2 funnel (local minima,
interpolation, refinement) is reused as it is.

| Level | What it does |
|---|---|
| 1 | Uniform grid at each time step: pairs closer than the padded threshold `L` |
| 2 | Local minima of each pair's sampled distance |
| 3 | Quadratic interpolation of the relative position, vectorized |
| 4 | Exact refinement of each pair with SGP4 and Newton's method |

### Design notes

- **The grid (cell hashing).** Space is cut into cubes of side `L`. Two
  points closer than `L` differ by less than `L` in every coordinate, so
  they sit in the same cell or in one of the 26 around it: only those are
  compared. In NumPy, with no Python loop over points: the three cell
  coordinates are packed into one int64 key, points are sorted by key so
  each cell becomes a contiguous run, and for each neighbour offset one
  `np.searchsorted` finds the neighbouring cell of every cell at once
  (moving by one cell adds a constant to the key). Only 14 of the 27
  offsets are used (the cell and the 13 "after" it), so each pair of cells
  is visited once. Checked against brute force on random points and on
  real positions.
- **Choosing the step.** As in stage 2, the grid must catch approaches
  that happen between samples, so `L = X + 22 km/s * step / 2`. A shorter
  step means more steps but a much smaller search volume (it grows as
  `L^3`). Measured on the real catalog, the grid costs 104 ms per step at
  60 s (`L` = 670 km, 285,000 pairs within `L`) and 18 ms at 20 s
  (`L` = 230 km, 29,000 pairs). 20 s gave the fastest total and is the
  default.
- **An orbital filter that was not worth it.** The classic perigee/apogee
  filter keeps only pairs whose radial shells overlap. On this catalog it
  still keeps 36% of the pairs, because most objects share the same low
  orbits (Starlink alone is about half the catalog), and the far pairs it
  removes are ones the grid never looks at anyway. Shells taken from mean
  elements would keep only 22%, but that is not safe: SGP4 positions move
  tens of km away from them, and a filter must never drop a real event.
- **Companions without per-pair memory.** There are too many pairs to keep
  a maximum distance for each, as stage 2 did per object. But a docked pair
  is within `X` at every step, so it shows up in the grid every time:
  counting steps only for pairs within `X` (a handful) is enough.

### Validation

- On 600 real objects, all-vs-all finds exactly the same 6,520 events
  (1 day, 50 km) as stage 2 run from every object, with the same miss
  distances to the nanometre.
- On the full catalog over 7 days, the events that involve the ISS are
  the same 13 that stage 2 finds for the ISS, with the same TCA and miss
  distance, and the same 10 companions (ISS modules and docked vehicles).
- Tests (`tests/test_all_vs_all.py`): the grid against brute force,
  including points on cell borders and NaN; synthetic crossings between
  two moving objects (between samples, on chunk and window edges);
  companion pairs; the whole pipeline against stage 2 on real orbits.

### Results

STAGE3_BENCHMARK

About 2.45 million events under 10 km in a week may look like a lot, but
almost all of them are Starlink satellites meeting each other in the same
thin orbital shells. Miss distances of a few metres are purely geometric:
the real uncertainty of the public orbital data is of the order of a
kilometre, so these are screening results, not collision predictions.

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
python -m screener.all_vs_all --km 10          # every pair (~30 min), events in data/events_all.csv
python -m benchmarks.bench_stage3    # run the stage 3 benchmark (~30 min)
python -m pytest                     # run the tests
```

## Data and CelesTrak usage policy

Orbital data comes from [CelesTrak](https://celestrak.org), maintained by
Dr. T.S. Kelso. CelesTrak asks clients not to download the same data more than
once every 2 hours, since it only updates a few times a day. The downloader
enforces this with a local cache; `--force` bypasses it and should be used
sparingly. The catalog file is not committed to the repository.
