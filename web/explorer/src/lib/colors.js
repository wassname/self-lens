// Unified physical-atlas continent palette across ALL lenses & depths (from one source of truth):
// Positive (> 0, reinforces): green lowlands -> olive -> gold hills -> snow-white peaks (a real continent).
// Negative (< 0, opposes, e.g. L16): shallow coastal blue -> deep ocean-blue trenches below sea level (0 = coastline).
// Fades to grey where |gain| < 3 SE.

export const LAND = ["#2a5c3c", "#588b55", "#9ab064", "#d6be7a", "#f5efe6"];
export const BIPOLAR_NEG = ["#c8e0ec", "#7db1c9", "#377496", "#14415f"];
export const BIPOLAR_POS = LAND;
const GREY = [216, 220, 222];
const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
const LAND_RGB = LAND.map(rgb), BNEG_RGB = BIPOLAR_NEG.map(rgb), BPOS_RGB = BIPOLAR_POS.map(rgb);

// 256-entry colour table per ramp: index = percentile * 255.
function table(stops) {
  const out = new Uint8Array(256 * 3);
  for (let j = 0; j < 256; j++) {
    const x = (j / 255) * (stops.length - 1), i = Math.min(Math.floor(x), stops.length - 2), f = x - i;
    for (let k = 0; k < 3; k++) out[3 * j + k] = stops[i][k] + f * (stops[i + 1][k] - stops[i][k]);
  }
  return out;
}
const LAND_T = table(LAND_RGB), BNEG_T = table(BNEG_RGB), BPOS_T = table(BPOS_RGB);

// Percentile via 1,024 quantiles of a sample of the values (a short binary search instead of one over millions).
function quantiles(values, n) {
  if (!n) return () => 0;
  const step = Math.max(1, Math.floor(n / 200000)), sample = [];
  for (let i = 0; i < n; i += step) sample.push(values[i]);
  const sorted = Float32Array.from(sample).sort(), q = new Float32Array(1024);
  for (let j = 0; j < 1024; j++) q[j] = sorted[Math.min(sorted.length - 1, Math.floor((j / 1023) * (sorted.length - 1)))];
  return (v) => { let lo = 0, hi = 1024; while (lo < hi) { const m = (lo + hi) >> 1; if (q[m] < v) lo = m + 1; else hi = m; } return lo / 1023; };
}

// grid.data is rows x cols x [gain, se] with row 0 at the bottom of the map; the image has row 0 at the top.
export function paint(grid) {
  const { rows, cols, data } = grid, n = rows * cols;
  const land = new Float32Array(n), trench = new Float32Array(n);
  let nl = 0, nt = 0;
  for (let i = 0; i < n; i++) { const g = data[2 * i]; if (g > 0) land[nl++] = g; else if (g < 0) trench[nt++] = -g; }
  const bipolar = nt > 0.02 * (nl + nt);
  const landRank = quantiles(land, nl), trenchRank = quantiles(trench, nt);
  const posT = bipolar ? BPOS_T : LAND_T;
  const px = new Uint8ClampedArray(n * 4);
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    const i = r * cols + c, g = data[2 * i];
    if (Number.isNaN(g)) continue; // sea stays transparent
    const o = ((rows - 1 - r) * cols + c) * 4, se = data[2 * i + 1];
    const t = g >= 0 ? posT : BNEG_T, j = 3 * Math.round(255 * (g >= 0 ? landRank(g) : trenchRank(-g)));
    const u = Math.min(Math.max((Math.abs(g) / se - 1) / 2, 0), 1), s = u * u * (3 - 2 * u);
    px[o] = GREY[0] + s * (t[j] - GREY[0]);
    px[o + 1] = GREY[1] + s * (t[j + 1] - GREY[1]);
    px[o + 2] = GREY[2] + s * (t[j + 2] - GREY[2]);
    px[o + 3] = 255;
  }
  const sortedLand = land.subarray(0, nl).sort();
  const ql = (p) => nl ? sortedLand[Math.min(nl - 1, Math.floor(p * nl))] : 0;
  if (bipolar) {
    const sortedTrench = trench.subarray(0, nt).sort();
    const qt = (p) => nt ? sortedTrench[Math.min(nt - 1, Math.floor(p * nt))] : 0;
    return { pixels: px, levels: [-qt(0.9), -qt(0.65), 0, ql(0.65), ql(0.9)] };
  }
  return { pixels: px, levels: [ql(0.5), ql(0.75), ql(0.9), ql(0.97)] };
}

export const legendGradient = `linear-gradient(90deg, ${[...BIPOLAR_NEG].reverse().join(", ")}, ${BIPOLAR_POS.slice(1).join(", ")})`;
export const landGradient = `linear-gradient(90deg, ${LAND.join(", ")})`;
