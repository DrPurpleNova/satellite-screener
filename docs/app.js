// Close approach explorer. Everything here only draws: all positions and
// distances come precomputed from screener/explore.py (data/*.json).
"use strict";

const EARTH_RADIUS_KM = 6378.137;
const BIN_HOURS = 3;          // timeline bar width
const PAGE_SIZE = 100;        // table rows shown at a time
const COLORS = { a: "#58a6ff", b: "#f0883e", tca: "#ff4d4f", earth: "#1f4e79" };
const PLOT_CONFIG = { displaylogo: false, responsive: true };
const DARK_LAYOUT = {
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "rgba(0,0,0,0)",
  font: { color: "#e6edf3", family: "system-ui, sans-serif" },
  margin: { l: 50, r: 10, t: 10, b: 40 },
};

const state = {
  events: [],       // every event, as objects
  tracks: null,     // 3D data, loaded after the events
  t0: 0,            // ms since 1970 of the time origin
  filtered: [],
  sortKey: "t",
  sortAsc: true,
  timeSlot: null,   // [startMs, endMs) or null for the whole week
  shown: PAGE_SIZE,
  selected: null,
};

const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------- formatting

function formatDistance(km) {
  return km < 1 ? `${Math.round(km * 1000)} m` : `${km.toFixed(2)} km`;
}

function formatTime(ms) {
  return new Date(ms).toISOString().replace("T", " ").slice(0, 19);
}

function escapeHtml(text) {
  return text.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
}

// ---------------------------------------------------------------- loading

async function loadJson(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return response.json();
}

async function main() {
  let data;
  try {
    data = await loadJson("data/events.json");
  } catch (err) {
    $("stats").textContent = `Could not load the data (${err.message}). ` +
      "Opening the file directly does not work: serve the folder, e.g. python -m http.server -d docs";
    return;
  }
  state.t0 = Date.parse(data.t0);
  const col = Object.fromEntries(data.columns.map((name, i) => [name, i]));
  state.events = data.rows.map((r, id) => ({
    id,
    t: state.t0 + r[col.t] * 1000,
    a: r[col.a], na: data.names[r[col.a]],
    b: r[col.b], nb: data.names[r[col.b]],
    miss: r[col.miss], v: r[col.v],
    fleet: r[col.fleet] === 1,
    track: r[col.track],
  }));
  showStats(data);
  bindControls();
  update();

  // The 3D data is larger: the table works while it loads.
  loadJson("data/tracks.json").then((tracks) => {
    state.tracks = tracks;
    if (state.selected) showDetail(state.selected);
  }).catch((err) => console.error(err));

  // A link like page#event=123 opens that event directly.
  const fromHash = new URLSearchParams(location.hash.slice(1)).get("event");
  if (fromHash !== null && state.events[Number(fromHash)]) select(state.events[Number(fromHash)]);
}

function showStats(data) {
  const start = Math.min(...state.events.map((e) => e.t));
  const end = Math.max(...state.events.map((e) => e.t));
  const sats = new Set(state.events.flatMap((e) => [e.a, e.b])).size;
  $("stats").textContent =
    `${state.events.length.toLocaleString("en")} close approaches under ` +
    `${data.threshold_km} km between ${sats.toLocaleString("en")} satellites, ` +
    `${formatTime(start).slice(0, 10)} to ${formatTime(end).slice(0, 10)} ` +
    `(out of ${data.total_events.toLocaleString("en")} screened events).`;
  $("source").textContent = `${data.source}. Snapshot generated ${data.generated_utc.slice(0, 10)}.`;
}

// ---------------------------------------------------------------- filtering

function bindControls() {
  for (const id of ["search", "maxkm", "hideFleet", "only3d"]) {
    $(id).addEventListener("input", () => { state.timeSlot = null; update(); });
  }
  $("clearTime").addEventListener("click", () => { state.timeSlot = null; update(); });
  $("more").addEventListener("click", () => { state.shown += PAGE_SIZE; renderTable(); });
  for (const th of document.querySelectorAll("th[data-key]")) {
    th.addEventListener("click", () => {
      const key = th.dataset.key;
      state.sortAsc = state.sortKey === key ? !state.sortAsc : true;
      state.sortKey = key;
      update();
    });
  }
}

function matchesQuery(e, query) {
  if (!query) return true;
  if (/^\d+$/.test(query)) return String(e.a) === query || String(e.b) === query;
  return e.na.toUpperCase().includes(query) || e.nb.toUpperCase().includes(query);
}

function update() {
  const query = $("search").value.trim().toUpperCase();
  const maxKm = Number($("maxkm").value);
  const hideFleet = $("hideFleet").checked;
  const only3d = $("only3d").checked;

  // Everything but the time slot: the timeline shows this set.
  const base = state.events.filter((e) =>
    e.miss < maxKm && !(hideFleet && e.fleet) && !(only3d && e.track < 0) && matchesQuery(e, query));
  drawTimeline(base);

  const [lo, hi] = state.timeSlot ?? [-Infinity, Infinity];
  state.filtered = base.filter((e) => e.t >= lo && e.t < hi);
  const key = state.sortKey;
  const sign = state.sortAsc ? 1 : -1;
  state.filtered.sort((x, y) => (x[key] < y[key] ? -sign : x[key] > y[key] ? sign : 0));
  state.shown = PAGE_SIZE;
  renderTable();
  $("clearTime").hidden = state.timeSlot === null;
}

// ---------------------------------------------------------------- timeline

function drawTimeline(events) {
  const binMs = BIN_HOURS * 3600e3;
  const n = Math.ceil((Math.max(...state.events.map((e) => e.t)) - state.t0) / binMs) || 1;
  const counts = new Array(n).fill(0);
  for (const e of events) counts[Math.min(n - 1, Math.floor((e.t - state.t0) / binMs))]++;
  const x = counts.map((_, i) => new Date(state.t0 + (i + 0.5) * binMs).toISOString());
  const colors = counts.map((_, i) => {
    const start = state.t0 + i * binMs;
    const inSlot = state.timeSlot === null || state.timeSlot[0] === start;
    return inSlot ? COLORS.a : "#30363d";
  });

  Plotly.react("timeline", [{
    type: "bar", x, y: counts, width: binMs * 0.9,
    marker: { color: colors },
    hovertemplate: "%{x|%a %d %b %H:%M} UTC<br>%{y} events<extra></extra>",
  }], {
    ...DARK_LAYOUT,
    margin: { l: 40, r: 10, t: 5, b: 30 },
    xaxis: { type: "date", gridcolor: "#30363d" },
    yaxis: { gridcolor: "#30363d", rangemode: "tozero" },
    bargap: 0,
    hovermode: "x",
  }, { ...PLOT_CONFIG, displayModeBar: false });

  const plot = $("timeline");
  plot.removeAllListeners?.("plotly_click");
  plot.on("plotly_click", (ev) => {
    const i = ev.points[0].pointIndex;
    const start = state.t0 + i * binMs;
    state.timeSlot = [start, start + binMs];
    update();
  });
}

// ---------------------------------------------------------------- table

function renderTable() {
  const rows = state.filtered.slice(0, state.shown).map((e) => `
    <tr data-id="${e.id}"${state.selected?.id === e.id ? ' class="selected"' : ""}>
      <td>${formatTime(e.t)}</td>
      <td>${escapeHtml(e.na)} <span class="muted">${e.a}</span></td>
      <td>${escapeHtml(e.nb)} <span class="muted">${e.b}</span></td>
      <td class="num">${formatDistance(e.miss)}</td>
      <td class="num">${e.v.toFixed(2)} km/s</td>
      <td class="num">${e.track >= 0 ? "●" : ""}</td>
    </tr>`);
  const body = document.querySelector("#events tbody");
  body.innerHTML = rows.join("");
  for (const tr of body.rows) {
    tr.addEventListener("click", () => select(state.events[Number(tr.dataset.id)]));
  }
  for (const th of document.querySelectorAll("th[data-key]")) {
    const sorted = th.dataset.key === state.sortKey;
    th.setAttribute("aria-sort", sorted ? (state.sortAsc ? "ascending" : "descending") : "none");
  }
  const total = state.filtered.length;
  $("count").textContent = total === 0 ? "No events match the filters."
    : `${Math.min(state.shown, total).toLocaleString("en")} of ${total.toLocaleString("en")}`;
  $("more").hidden = state.shown >= total;
}

// ---------------------------------------------------------------- one event

function select(e) {
  state.selected = e;
  history.replaceState(null, "", `#event=${e.id}`);
  for (const tr of document.querySelectorAll("#events tbody tr")) {
    tr.classList.toggle("selected", Number(tr.dataset.id) === e.id);
  }
  showDetail(e);
  $("detail").scrollIntoView({ behavior: "smooth", block: "start" });
}

function showDetail(e) {
  $("detail").hidden = false;
  $("detailTitle").innerHTML =
    `<span class="sat-a">${escapeHtml(e.na)}</span> and <span class="sat-b">${escapeHtml(e.nb)}</span>`;
  const track = e.track >= 0 && state.tracks ? state.tracks.tracks[e.track] : null;
  const cells = [
    ["Closest approach (UTC)", formatTime(e.t)],
    ["Distance", formatDistance(e.miss)],
    ["Relative speed", `${e.v.toFixed(2)} km/s (${Math.round(e.v * 3600).toLocaleString("en")} km/h)`],
    ["NORAD ids", `<span class="sat-a">${e.a}</span> / <span class="sat-b">${e.b}</span>`],
  ];
  if (track) cells.push(["Where B passes, seen from A", describeOffset(track.ric), "wide"]);
  $("card").innerHTML = cells.map(([label, value, cls]) =>
    `<div class="${cls ?? ""}"><span class="label">${label}</span><span class="value">${value}</span></div>`).join("");

  const has3d = Boolean(track);
  document.querySelector(".views").hidden = !has3d;
  $("no3d").hidden = has3d || (e.track >= 0 && !state.tracks);
  if (has3d) {
    drawGlobe(e, track);
    drawFlyby(e, track);
  }
}

// RIC: radial (up), in-track (ahead), cross-track (to the side).
function describeOffset([r, i, c]) {
  const part = (km, plus, minus) => `${formatDistance(Math.abs(km))} ${km >= 0 ? plus : minus}`;
  return [part(r, "above", "below"), part(i, "ahead", "behind"), part(c, "to the left", "to the right")]
    .join(", ");
}

function earthSurface() {
  const n = 36;
  const x = [], y = [], z = [];
  for (let i = 0; i <= n; i++) {
    const lat = -Math.PI / 2 + (Math.PI * i) / n;
    const rx = [], ry = [], rz = [];
    for (let j = 0; j <= 2 * n; j++) {
      const lon = (Math.PI * j) / n;
      rx.push(EARTH_RADIUS_KM * Math.cos(lat) * Math.cos(lon));
      ry.push(EARTH_RADIUS_KM * Math.cos(lat) * Math.sin(lon));
      rz.push(EARTH_RADIUS_KM * Math.sin(lat));
    }
    x.push(rx); y.push(ry); z.push(rz);
  }
  return {
    type: "surface", x, y, z, showscale: false, hoverinfo: "skip",
    colorscale: [[0, COLORS.earth], [1, COLORS.earth]],
    lighting: { ambient: 0.7, diffuse: 0.5 }, opacity: 1,
  };
}

function orbitTrace(points, color, name) {
  return {
    type: "scatter3d", mode: "lines", name,
    x: points.map((p) => p[0]), y: points.map((p) => p[1]), z: points.map((p) => p[2]),
    line: { color, width: 5 }, hoverinfo: "name",
  };
}

function drawGlobe(e, track) {
  const mid = Math.floor(track.ta.length / 2);
  const p = track.ta[mid];
  const extent = Math.max(...track.ta.concat(track.tb).flat().map(Math.abs)) * 1.05;
  const axis = { visible: false, range: [-extent, extent] };
  const norm = Math.hypot(...p);
  // Look at the closest approach from outside, slightly from above.
  const eye = { x: (1.6 * p[0]) / norm, y: (1.6 * p[1]) / norm, z: (1.6 * p[2]) / norm + 0.3 };

  Plotly.react("globe", [
    earthSurface(),
    orbitTrace(track.ta, COLORS.a, e.na),
    orbitTrace(track.tb, COLORS.b, e.nb),
    {
      type: "scatter3d", mode: "markers", name: "Closest approach",
      x: [p[0]], y: [p[1]], z: [p[2]],
      marker: { size: 6, color: COLORS.tca },
      hovertemplate: `Closest approach<br>${formatDistance(e.miss)}<extra></extra>`,
    },
  ], {
    ...DARK_LAYOUT,
    margin: { l: 0, r: 0, t: 0, b: 0 },
    showlegend: true,
    legend: { x: 0, y: 1, bgcolor: "rgba(13,17,23,0.6)" },
    scene: {
      xaxis: axis, yaxis: axis, zaxis: axis,
      aspectmode: "cube",
      camera: { eye },
    },
  }, PLOT_CONFIG);
}

function drawFlyby(e, track) {
  const half = state.tracks.dist_half_s;
  const step = state.tracks.dist_step_s;
  const t = track.dist.map((_, i) => -half + i * step);
  // Log scale: 0 m cannot be drawn, so very small values are clipped at 1 m.
  const d = track.dist.map((km) => Math.max(km, 0.001));

  Plotly.react("flyby", [{
    type: "scatter", mode: "lines", x: t, y: d,
    line: { color: COLORS.b, width: 3 },
    hovertemplate: "%{x} s: %{y:.3f} km<extra></extra>",
  }, {
    type: "scatter", mode: "markers+text", x: [0], y: [Math.max(e.miss, 0.001)],
    marker: { color: COLORS.tca, size: 10 },
    text: [formatDistance(e.miss)], textposition: "top right",
    hoverinfo: "skip",
  }], {
    ...DARK_LAYOUT,
    showlegend: false,
    xaxis: { title: { text: "seconds from closest approach" }, gridcolor: "#30363d", zeroline: false },
    yaxis: {
      title: { text: "distance" }, type: "log", gridcolor: "#30363d",
      tickvals: [0.001, 0.01, 0.1, 1, 10, 100, 1000],
      ticktext: ["1 m", "10 m", "100 m", "1 km", "10 km", "100 km", "1000 km"],
    },
  }, PLOT_CONFIG);
}

main();
