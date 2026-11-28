# Satellite Screener

[![Tests](https://github.com/DrPurpleNova/satellite-screener/actions/workflows/tests.yml/badge.svg)](https://github.com/DrPurpleNova/satellite-screener/actions/workflows/tests.yml)

Find close approaches between Earth satellites over the next 7 days, starting
from the public [CelesTrak](https://celestrak.org) catalog of active objects
(~17,000 of them).

The obvious approach compares every pair of satellites at every time step:
about 143 million pairs times 10,000 steps. The goal of this project is to get
the same answer without doing that, using orbital filters, spatial data
structures and vectorized NumPy, and to measure how much each idea helps.

**[Explore one week of close approaches in your browser →](https://drpurplenova.github.io/satellite-screener/)**

> Personal learning project, built step by step during my first year of a
> bachelor's degree in Artificial Intelligence.

## Roadmap

| Stage | Goal | Status |
|---|---|---|
| 1 | Catalog to future positions: load OMM data, propagate with SGP4 | Done |
| 2 | One satellite against the whole catalog | Done |
| 3 | All against all, with a spatial grid | Done |
| 4 | Validation against CelesTrak SOCRATES, benchmarks | Done |
| 5 | Interactive web page to explore the results | Done |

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
  `L^3`). Measured on the real catalog (on a cloud test machine), the grid costs
  104 ms per step at 60 s (`L` = 670 km, 285,000 pairs within `L`) and 18 ms at 20 s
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

`benchmarks/bench_stage3.py` times each level, the grid alone, and the naive
approach (every pair at one step, extrapolated). The naive method gets the
coarser 60 s step of stage 2, the most favourable comparison for it.

Results on my PC (AMD Zen 4 CPU, Windows 11, Python 3.14.6, numpy 2.5.4,
sgp4 2.27). 16,931 objects, 7 days at 20 s = 30,241 steps, X = 10 km,
grid cell 230 km:

| Measure | Result |
|---|---|
| Naive: all pairs at one step | 6.2 s |
| Naive: extrapolated to 10,081 steps (60 s) | 17 h |
| Grid alone, per step | 32.7 ms |
| Propagation | 3.5 min |
| Levels 1-3 (grid, minima, interpolation) | 21.0 min |
| Level 4 (Newton refinement) | 3.5 min |
| **Total** | **28.0 min** |
| **Speedup over naive** | **37x** |
| Peak memory | 463 MB |

| Funnel level | Count |
|---|---|
| All (pair, step) combinations | 4,334,167,790,515 |
| 1. Close samples found by the grid (< 230 km) | 882,866,872 |
| 2. Local minima | 314,427,944 |
| 3. Candidates after interpolation | 2,983,112 |
| 4. **Events under 10 km** | **2,533,772** |
| Companion pairs (always within 10 km) | 72 |

The grid looks at one (pair, step) combination in about 5,000. Most of the
time now goes into the per-step work of levels 1-3 in NumPy (sorting,
searching and indexing ~17,000 points 30,000 times), which is the natural
target for the next optimizations.

About 2.5 million events under 10 km in a week may look like a lot, but
almost all of them are Starlink satellites meeting each other in the same
thin orbital shells. Miss distances of a few metres are purely geometric:
the real uncertainty of the public orbital data is of the order of a
kilometre, so these are screening results, not collision predictions.

## Validation against CelesTrak SOCRATES (stage 4)

[SOCRATES](https://celestrak.org/SOCRATES/) is CelesTrak's public
conjunction service. It regularly screens the active satellites
against the whole catalog with SGP4 (in AGI's STK/CAT) for the next 7 days
and publishes every approach under 5 km. It solves the same problem with
independent, professional software, so it is a natural external check of
this whole pipeline. `screener/socrates.py` matches its events with ours
one by one.

### Making the comparison fair

The two lists cannot simply be counted against each other, because the two
screenings do not look for exactly the same thing:

- **Same window.** `all_vs_all --start` runs on the SOCRATES window
  (27 Nov 13:00 to 4 Dec 13:00 UTC), with the catalog downloaded at the
  same time as the SOCRATES results.
- **Same objects.** SOCRATES screens active satellites against 33,014
  objects, debris and rocket bodies included; this project only has the
  active ones. Events involving an object we do not have (50,856 of
  176,363) are left out.
- **Same element sets, where possible.** SOCRATES ran on the orbital data
  of 27 November; ours is about a day newer, and most objects got new
  element sets in between. The SOCRATES file gives, for each object, the
  days from its element set epoch to the TCA, so we can tell when both
  objects used exactly the same element sets as ours. On those events
  (2,022) the inputs are identical and any difference comes from the
  code. On the others, differences mostly measure how much the orbital
  data changed in a day.
- **Thresholds.** A SOCRATES event at 4.9 km may be 5.1 km for us, so it is
  looked up in our 10 km list. Our events are checked only under 5 km.
- **Matching.** Two events match if they involve the same pair and their
  TCAs are at most 5 minutes apart (two passes of the same pair are at
  least ~45 minutes apart), one to one, closest first. As in the grid,
  each event becomes one integer (`pair * 2^31 + milliseconds`), so a sort
  and two `np.searchsorted` calls find all candidates without a loop over
  pairs.

### What the comparison found

- **Formation flying.** At first only half of the same-element events
  were matched. The missing ones were all pairs flying in formation
  (relative speed ~1 m/s, e.g. SUPERVIEW NEO-2 03/04): our code reports
  them once as companions, SOCRATES lists every minimum of their distance,
  once per orbit. Our distance at the SOCRATES TCA was identical to theirs,
  so `all_vs_all` now saves the companion pairs and the comparison counts
  those events apart (1,448).
- **Intra-fleet pairs.** SOCRATES skips most pairs of fully operational
  satellites of the same constellation (their operators have better data).
  That rule is not public, so our events are split by group: "fleet" means
  both objects are operational (`+` in the SATCAT) and the names share
  the constellation prefix (STARLINK, ONEWEB, ...).

### Results

Same element sets (2,022 events): **every SOCRATES event is found**, and
the numbers agree to the resolution of the SOCRATES file (it rounds
distances to 1 m and speeds to 1 m/s).

| Ours - SOCRATES, same element sets | Median | 95th percentile |
|---|---|---|
| TCA | 1 ms | 12 ms |
| Miss distance | 0.3 m | 4.3 m |
| Relative speed | 0.3 m/s | 0.5 m/s |

Only a handful of events differ by more than 15 m, the largest being 132 m
(TIGRISAT and PUNCH-WFI 2, 30 November). The likely cause is a small
difference between the two SGP4 implementations (STK's and the reference
code by Vallado used by the `sgp4` library) for those orbits; it was not
investigated further.

Different element sets (122,037 events): recall falls with the distance
from the SOCRATES run, because two element sets of the same object one day
apart give positions that drift further apart every day.

| Day of the window | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| SOCRATES events found | 80% | 66% | 55% | 46% | 38% | 32% | 27% |
| Median miss distance difference | 0.5 km | 0.8 km | 1.0 km | 1.3 km | 1.4 km | 1.4 km | 1.6 km |

Our events under 5 km also found by SOCRATES:

| Group | Found in SOCRATES |
|---|---|
| Different constellations | 32,978 / 83,209 (40%) |
| Same constellation, not both operational | 444 / 3,186 (14%) |
| Same constellation, both operational ("fleet") | 4,853 / 455,836 (1%) |

The comparison confirms that the screening is correct: with the same input
it gives the same answer as a professional tool, event by event. It also
shows the real limit of this kind of screening. Public orbital data
changes enough in one day that, a week ahead, most predicted encounters
under 5 km move by kilometres or disappear. This is why SOCRATES is
recomputed regularly, and why results like these are a screening, not a
collision forecast.

## Explore the results (web page)

The [web page](https://drpurplenova.github.io/satellite-screener/) shows one week of close approaches under 1 km.
Search for a satellite by name or NORAD id, filter the events on a timeline,
and open one to see both orbits around the Earth and how the distance drops
in the two minutes around the closest approach.

The page only draws: every position comes from this project's own SGP4 code.
`screener/explore.py` turns the screening results into two JSON files in
`docs/data/`, and GitHub Pages serves the `docs/` folder as it is, with no
build step:

- `events.json`: every event under 1 km, one compact row each (time, the two
  NORAD ids, distance, relative speed), with each name stored only once;
- `tracks.json`: for the 1,000 closest events, one orbit of each object
  centred on the closest approach and the distance every 2 s over +- 60 s.

Before exporting, `explore.py` recomputes the distance of every event and
refuses to continue if it does not match the CSV: this catches a catalog
downloaded after the screening run. Most events under 1 km are between
satellites of the same constellation (e.g. two Starlinks, kept apart by their
operator); the page hides those by default.

To look at it locally (opening `index.html` directly does not work, because
browsers block `fetch` on local files):

```bash
python -m http.server -d docs 8000   # then open http://localhost:8000
```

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
python -m screener.all_vs_all --km 10 --start 2026-11-27T13:00 --csv data/socrates/events_ours.csv
python -m screener.socrates --start 2026-11-27T13:00   # compare with SOCRATES (files in data/socrates/)
python -m screener.explore --km 1    # export the events for the web page (docs/data/)
python -m pytest                     # run the tests
```

## Data and CelesTrak usage policy

Orbital data comes from [CelesTrak](https://celestrak.org), maintained by
Dr. T.S. Kelso. CelesTrak asks clients not to download the same data more than
once every 2 hours, since it only updates a few times a day. The downloader
enforces this with a local cache; `--force` bypasses it and should be used
sparingly. The catalog file is not committed to the repository.

For stage 4, the SOCRATES results
([sort-minRange.csv](https://celestrak.org/SOCRATES/sort-minRange.csv)),
the SATCAT records of the active objects and a copy of the catalog were
downloaded once, by hand, into `data/socrates/` (not committed either).

The web page in `docs/` contains only results computed by this project
(close approach times, distances and positions), not the orbital elements
themselves, and credits CelesTrak as the source.

## How this was built

Built with AI-assisted development (Claude Code). I defined the stages,
reviewed each design decision and its explanation, ran the benchmarks and
validation on my machine, and documented the results.
