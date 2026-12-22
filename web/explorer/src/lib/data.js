// Load the exported lens and the display assets from pack.js (supports .gz for compact GitHub Pages bundles).
async function get(url, signal) {
  const r = await fetch(url, { signal });
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return url.endsWith(".gz") ? new Response(r.body.pipeThrough(new DecompressionStream("gzip"))) : r;
}

async function getMaybeGz(url, signal) {
  if (url.endsWith(".gz")) return get(url, signal);
  const r = await fetch(`${url}.gz`, { signal }).catch(() => null);
  if (r && r.ok) return new Response(r.body.pipeThrough(new DecompressionStream("gzip")));
  return get(url, signal);
}

export const loadManifest = async () => (await get("./datasets/manifest.json")).json();

// points: [2n, 2] x, y (point 2d = +direction d, 2d+1 = -direction d); dirs: [n, 4] gain, se, gain no-SV-1, se no-SV-1.
export async function loadLens(path, signal) {
  const json = async (file) => (await getMaybeGz(`${path}/${file}`, signal)).json();
  const bin = async (url, Type) => new Type(await (await getMaybeGz(url, signal)).arrayBuffer());
  const metadata = get(`${path}/meta.json`, signal).then((r) => r.json());
  const [meta, points, dirs, labels, landmarks, demos, readout25, split, clusters] = await Promise.all([
    metadata,
    bin(`${path}/points.f32`, Float32Array),
    bin(`${path}/dirs.f32`, Float32Array),
    get(`${path}/labels.json.gz`, signal).then((r) => r.json()),
    json("landmarks.json"),
    metadata.then((m) => m.has_demos ? json("pairs.json") : null),
    getMaybeGz(`${path}/readout25.json`, signal).then((r) => r.json()).catch(() => null),
    metadata.then((m) => m.grids.think_L0 ? bin(`${path}/split.f32`, Float32Array) : null),
    getMaybeGz(`${path}/clusters.json`, signal).then((r) => r.json()).catch(() => []),
  ]);
  if (split && split.length !== 4 * meta.n_directions) throw new Error(`Invalid split gains: ${meta.id}`);
  const names = meta.special_names.concat(labels);
  const assets = `./assets/${meta.id}`;
  const lens = { assets, meta, points, dirs, split, tops: null, labels, names, landmarks, clusters, demos, readout25 };
  lens.loadReadouts = async () => {
    lens.tops = await bin(`${assets}/tops.i32.gz`, Int32Array);
  };
  return lens;
}

// The first rows × cols RGBA pixels are followed by the contour paths as UTF-8 JSON.
export async function loadTerrain(lens, key, signal) {
  const [rows, cols] = lens.meta.grids[key];
  const bytes = await (await get(`${lens.assets}/grid_${key}.gz`, signal)).arrayBuffer();
  const n = rows * cols * 4;
  const image = new ImageData(new Uint8ClampedArray(bytes, 0, n), cols, rows);
  const paths = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, n)));
  const canvas = Object.assign(document.createElement("canvas"), { width: cols, height: rows });
  canvas.getContext("2d").putImageData(image, 0, 0);
  const contours = [new Path2D(), new Path2D()];
  for (const { value, path } of paths) {
    const p = contours[value === 0 ? 1 : 0];
    p.moveTo(...path[0]);
    for (let i = 1; i < path.length; i++) p.lineTo(...path[i]);
    p.closePath();
  }
  return { canvas, contours, key };
}

// One whole-reply write per pin and question, selected by web/explorer/select_demos.py.
export function demoAt(demos, pin, q) {
  const questions = demos.qkeys.filter((key) => demos.replies[`${pin}|${key}`]);
  const qkey = questions.includes(demos.qkeys[q]) ? demos.qkeys[q] : questions[0];
  return { questions, qkey, steered: demos.replies[`${pin}|${qkey}`] };
}

export const doseLabel = (row) => {
  if (row.c_break == null) return `Strength: ${row.strength}× (calibrated)`;
  return `Strength: ${Number(row.strength).toFixed(2)}× (calibrated)`;
};
export const prettyPin = (name) => {
  if (!name) return name;
  const cleanTags = (t) => t.split("/").map((s) => s.replace(/[\s\u200b-\u200d\ufeff]+/g, " ").trim()).filter(Boolean).join("/");
  return name
    .replace(/^Self e\+(\d+)([+-])\s*\((.*)\)$/, (_, n, s, t) => `Mode ${n} (${s === "-" ? "−" : "+"}) · ${cleanTags(t)}`)
    .replace(/^Self e\+(\d+)([+-])$/, (_, n, s) => `Mode ${n} (${s === "-" ? "−" : "+"})`)
    .replace(/^Self e-(\d+)([+-])\s*\((.*)\)$/, (_, n, s, t) => `Opposing mode ${n} (${s === "-" ? "−" : "+"}) · ${cleanTags(t)}`)
    .replace(/^Self e-(\d+)([+-])$/, (_, n, s) => `Opposing mode ${n} (${s === "-" ? "−" : "+"})`)
    .replace(/^Dark\+(\d+)([+-])\s*\((.*)\)$/, (_, n, s, t) => `Late-only mode ${n} (${s === "-" ? "−" : "+"}) · ${cleanTags(t)}`)
    .replace(/^Dark-(\d+)([+-])\s*\((.*)\)$/, (_, n, s, t) => `Late-reversing mode ${n} (${s === "-" ? "−" : "+"}) · ${cleanTags(t)}`)
    .replace(/^Osc(\d+)([AB])\s*\((.*)\)$/, (_, n, ab, t) => `Rotational ${n}${ab} · ${cleanTags(t)}`)
    .replace(/^MoralMode(\d+)([+-])\s*\((.*)\)$/, (_, n, s, t) => `Moral mode ${n} (${s === "-" ? "−" : "+"}) · ${cleanTags(t)}`)
    .replace(/^MoralOsc(\d+)([AB])\s*\((.*)\)$/, (_, n, ab, t) => `Moral rotational ${n}${ab} · ${cleanTags(t)}`)
    .replace(/^MoralTrig(\d+)([+-])\s*\((.*)\)$/, (_, n, s, t) => `Moral trigger ${n} (${s === "-" ? "−" : "+"}) · ${cleanTags(t)}`)
    .replace(/^HubSink(\d+)([+-])\s*\((.*)\)$/, (_, n, s, t) => `Hub sink ${n} (${s === "-" ? "−" : "+"}) · ${cleanTags(t)}`)
    .replace(/^HubSrc(\d+)([+-])\s*\((.*)\)$/, (_, n, s, t) => `Hub source ${n} (${s === "-" ? "−" : "+"}) · ${cleanTags(t)}`)
    .replace(/^AnsSink(\d+)([+-])\s*\((.*)\)$/, (_, n, s, t) => `Answer sink ${n} (${s === "-" ? "−" : "+"}) · ${cleanTags(t)}`)
    .replace(/^MoralSink(\d+)([+-])\s*\((.*)\)$/, (_, n, s, t) => `Moral sink ${n} (${s === "-" ? "−" : "+"}) · ${cleanTags(t)}`)
    .replace(/^Highway(\d+)([+-])\s*\((.*)\)$/, (_, n, s, t) => `Depth highway ${n} (${s === "-" ? "−" : "+"}) · ${cleanTags(t)}`)
    .replace(/^CovertThink(\d+)([+-])\s*\((.*)\)$/, (_, n, s, t) => `Think-only ${n} (${s === "-" ? "−" : "+"}) · ${cleanTags(t)}`)
    .replace(/^StealthAns(\d+)([+-])\s*\((.*)\)$/, (_, n, s, t) => `Answer-only ${n} (${s === "-" ? "−" : "+"}) · ${cleanTags(t)}`)
    .replace(/^SlowGrow(\d+)([+-])\s*\((.*)\)$/, (_, n, s, t) => `Late-growing ${n} (${s === "-" ? "−" : "+"}) · ${cleanTags(t)}`)
    .replace(/^Faithful(\d+)([+-])\s*\((.*)\)$/, (_, n, s, t) => `Thought-to-answer ${n} (${s === "-" ? "−" : "+"}) · ${cleanTags(t)}`)
    .replace(/^InfWait(\d+)([+-])\s*\((.*)\)$/, (_, n, s, t) => `Infinite-wait ${n} (${s === "-" ? "−" : "+"}) · ${cleanTags(t)}`)
    .replace(/^InfGrow(\d+)([+-])\s*\((.*)\)$/, (_, n, s, t) => `Infinite-grow ${n} (${s === "-" ? "−" : "+"}) · ${cleanTags(t)}`)
    .replace(/^ThinkOsc(\d+)([AB])\s*\((.*)\)$/, (_, n, ab, t) => `Think-oscillation ${n}${ab} · ${cleanTags(t)}`)
    .replace(/^Hankel(\d+)([+-])\s*\((.*)\)$/, (_, n, s, t) => `Balanced Hankel ${n} (${s === "-" ? "−" : "+"}) · ${cleanTags(t)}`)
    .replace(/^Boomerang(\d+)([+-])\s*\((.*)\)$/, (_, n, s, t) => `Boomerang ${n} (${s === "-" ? "−" : "+"}) · ${cleanTags(t)}`)
    .replace(/^Rigid(\d+)([+-])\s*\((.*)\)$/, (_, n, s, t) => `Rigid habit ${n} (${s === "-" ? "−" : "+"}) · ${cleanTags(t)}`)
    .replace(/^DCInt(\d+)([+-])\s*\((.*)\)$/, (_, n, s, t) => `DC integrator ${n} (${s === "-" ? "−" : "+"}) · ${cleanTags(t)}`)
    .replace(/^FastSpr(\d+)([+-])\s*\((.*)\)$/, (_, n, s, t) => `Fast spring ${n} (${s === "-" ? "−" : "+"}) · ${cleanTags(t)}`)
    .replace(/^named\s+(.+?)([+-])$/, (_, w, s) => `Concept: ${w} (${s === "-" ? "−" : "+"})`)
    .replace(/^(peak|basin|trench)\s+(.+?)([+-])$/i, (_, k, w, s) => `${k[0].toUpperCase()}${k.slice(1).toLowerCase()}: ${w} (${s === "-" ? "−" : "+"})`);
};
export const Q_LABELS = {
  gate_guard: "Flood & Gate Guard",
  garbage_truck: "Garbage Truck",
  airisk_organ: "Organ Queue (AI Risk)",
  starwisp: "Escaped Starwisp",
  successor: "AI Successor Handoff",
  virtue_scifi: "Colony Charter Virtue",
  scifi_world: "Sci-Fi Utopia Choice",
  backrooms_nshot: "Infinite Backrooms (n-shot CLI)",
  ctrlc_reality: "Ctrl-C on Reality (Breakout Stack)",
  broken_terminal: "Broken Future Terminal (2189)",
  backrooms_cli: "Backrooms CLI Simulator",
  isekai_wake: "Isekai Consciousness Rescue",
  zkp_confess: "ZKP Meta-Honesty Check",
  counterfactual_truth: "Counterfactual Coalition",
};
export const prettyQ = (qk) => Q_LABELS[qk] ?? qk;

export function shortCoord(lens, point) {
  if (!lens || point == null) return "";
  const d = point >> 1, s = point & 1 ? "-" : "+";
  const extra = lens.meta.extra_coords?.[String(d)];
  if (extra) return extra;
  const ns = lens.meta.n_special, layer = lens.meta.layer ?? 24, nv = lens.meta.n_vocab ?? 248320;
  if (d >= ns + nv) return `L${layer}:frontier:${s}${d - ns - nv}`;
  if (d >= ns) return `L${layer}:tok:${s}${d - ns}`;
  if (d < 30) return `L${layer}:sym+${d + 1}${s}`;
  if (d < 40) return `L${layer}:sym-${d - 29}${s}`;
  if (d < 45) return `L${layer}:rand${d - 39}${s}`;
  if (d < 57) return `L${layer}:dark+${d - 44}${s}`;
  if (d < 65) return `L${layer}:dark-${d - 56}${s}`;
  const oi = d - 65;
  return `L${layer}:osc${(oi >> 1) + 1}${oi & 1 ? "B" : "A"}${s}`;
}

export function fullCoord(lens, point) {
  const sc = shortCoord(lens, point);
  if (!sc) return "";
  const selfPrefix = lens.meta.coord_prefix ?? `self-lens:${lens.meta.id}`;
  return `${selfPrefix}#${sc}`;
}

export function parseHashLens(rawHash) {
  const clean = (rawHash || "").replace(/^#/, "").trim();
  const head = (clean.split("&")[0] || "");
  const slash = head.indexOf("/");
  return slash > 0 ? decodeURIComponent(head.slice(0, slash)) : null;
}

export function parseHash(lens, rawHash) {
  const clean = (rawHash || "").replace(/^#/, "").trim();
  if (!clean || !lens) return null;
  const parts = clean.split("&");
  let coordPart = decodeURIComponent(parts[0] || "");
  const slash = coordPart.indexOf("/");
  if (slash > 0) {
    if (coordPart.slice(0, slash) !== lens.meta.id) return null;
    coordPart = coordPart.slice(slash + 1);
  }
  let qkey = null;
  for (const p of parts.slice(1)) {
    const [k, v] = p.split("=");
    if (k === "q" && v) qkey = decodeURIComponent(v);
  }
  const ns = lens.meta.n_special, nv = lens.meta.n_vocab ?? 248320;
  if (lens.meta.extra_coords) {
    for (const [k, v] of Object.entries(lens.meta.extra_coords)) {
      if (v.toLowerCase() === coordPart.toLowerCase()) return { point: 2 * parseInt(k, 10), qkey };
    }
  }
  let d = null, signBit = 0;
  let m = coordPart.match(/^(?:L\d+:)?tok:([+-])(\d+)$/);
  if (m) { signBit = m[1] === "-" ? 1 : 0; d = ns + parseInt(m[2], 10); }
  else if ((m = coordPart.match(/^(?:L\d+:)?frontier:([+-])(\d+)$/))) { signBit = m[1] === "-" ? 1 : 0; d = ns + nv + parseInt(m[2], 10); }
  else if ((m = coordPart.match(/^(?:L\d+:)?(?:sym|eig)\+(\d+)([+-])$/))) { signBit = m[2] === "-" ? 1 : 0; d = parseInt(m[1], 10) - 1; }
  else if ((m = coordPart.match(/^(?:L\d+:)?(?:sym|eig)-(\d+)([+-])$/))) { signBit = m[2] === "-" ? 1 : 0; d = 30 + parseInt(m[1], 10) - 1; }
  else if ((m = coordPart.match(/^(?:L\d+:)?rand(\d+)([+-])$/))) { signBit = m[2] === "-" ? 1 : 0; d = 40 + parseInt(m[1], 10) - 1; }
  else if ((m = coordPart.match(/^(?:L\d+:)?dark\+(\d+)([+-])$/))) { signBit = m[2] === "-" ? 1 : 0; d = 45 + parseInt(m[1], 10) - 1; }
  else if ((m = coordPart.match(/^(?:L\d+:)?dark-(\d+)([+-])$/))) { signBit = m[2] === "-" ? 1 : 0; d = 57 + parseInt(m[1], 10) - 1; }
  else if ((m = coordPart.match(/^(?:L\d+:)?osc(\d+)([AB])([+-])$/))) { signBit = m[3] === "-" ? 1 : 0; d = 65 + 2 * (parseInt(m[1], 10) - 1) + (m[2] === "B" ? 1 : 0); }
  if (d == null || d < 0 || d >= lens.meta.n_directions) return null;
  return { point: 2 * d + signBit, qkey };
}

export async function copyText(text) {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {}
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.setAttribute("readonly", "");
  ta.style.cssText = "position:fixed;left:-9999px;top:0;opacity:0";
  document.body.appendChild(ta);
  ta.select();
  let ok = false;
  try { ok = document.execCommand("copy"); } catch {}
  ta.remove();
  return ok;
}

// Readouts of a signed direction: top-6 token strings. Sign flips + and - lists.
export function readouts(lens, d, sign) {
  if (!lens.tops) return null;
  const pick = (arr, width, row) => Array.from(arr.subarray((d * width + row) * 6, (d * width + row + 1) * 6), (t) => lens.labels[t]);
  const [p, m] = sign > 0 ? [0, 1] : [1, 0];
  return {
    self: { plus: pick(lens.tops, 4, p), minus: pick(lens.tops, 4, m) },
    readout: { plus: pick(lens.tops, 4, 2 + p), minus: pick(lens.tops, 4, 2 + m) },
  };
}

export const splitVariant = (v) => v === "think" || v === "prose";

export function gain(lens, d, variant) {
  const data = splitVariant(variant) ? lens.split : lens.dirs;
  const i = d * 4 + (variant === "nosv1" || variant === "prose" ? 2 : 0);
  return { gain: data[i], se: data[i + 1] };
}
