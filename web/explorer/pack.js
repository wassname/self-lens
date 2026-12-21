// Build the terrain once, not on the reader's first zoom. Run npm run build after exporting grids or readouts.
// The browser still reads demos and labels directly, so adding replies needs no rebuild. — PI/GPT-6.3 Astra
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { gzipSync } from "node:zlib";
import { contours } from "d3-contour";
import { paint } from "./src/lib/colors.js";

function terrain(data, rows, cols, bounds) {
  if (data.length !== rows * cols * 2) throw new Error(`Expected ${rows} × ${cols} gain/SE pairs`);
  const { pixels, levels } = paint({ data, rows, cols });
  // Same subsampling as the interactive renderer: at most 500 columns.
  const step = Math.max(1, Math.ceil(cols / 500)), sc = Math.floor(cols / step), sr = Math.floor(rows / step);
  const values = new Float64Array(sc * sr);
  for (let r = 0; r < sr; r++) for (let c = 0; c < sc; c++) {
    const g = data[2 * (r * step * cols + c * step)];
    values[r * sc + c] = Number.isNaN(g) ? -1e9 : g;
  }
  const [x0, y0, x1, y1] = bounds, paths = [];
  for (const ct of contours().size([sc, sr]).thresholds(levels)(values))
    for (const poly of ct.coordinates) for (const ring of poly)
      paths.push({ value: ct.value, path: ring.map(([cx, cy]) => [x0 + ((cx * step) / cols) * (x1 - x0), y0 + ((cy * step) / rows) * (y1 - y0)]) });
  return Buffer.concat([Buffer.from(pixels.buffer), Buffer.from(JSON.stringify(paths))]);
}

export function pack(dir) {
  const json = (path) => JSON.parse(readFileSync(path, "utf8"));
  for (const { path } of json(join(dir, "datasets/manifest.json")).datasets) {
    const src = join(dir, path), meta = json(join(src, "meta.json"));
    const dest = join(dir, "assets", meta.id);
    mkdirSync(dest, { recursive: true });
    const save = (file, bytes) => writeFileSync(join(dest, `${file}.gz`), gzipSync(bytes));
    save("tops.i32", readFileSync(join(src, "tops.i32")));
    for (const [key, [rows, cols]] of Object.entries(meta.grids)) {
      const raw = readFileSync(join(src, `grid_${key}.f32`));
      const data = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
      save(`grid_${key}`, terrain(data, rows, cols, meta.bounds));
    }
  }
}
