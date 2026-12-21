<!-- Cached elevation and contours underneath a native SVG of clickable labels and pins. — PI/GPT-6.3 Astra -->
<script>
  import { onMount, untrack } from "svelte";
  import { select, pointer } from "d3-selection";
  import { zoom as zoomBehavior, zoomIdentity } from "d3-zoom";
  import { demoAt, doseLabel, loadTerrain, prettyPin } from "./data.js";
  import { splitReply } from "./loop.js";
  import { legendGradient, landGradient } from "./colors.js";

  let { lens, variant, selected, pins, tooltip, q, onpick, onpin } = $props();
  let el, canvas, width = $state(1), height = $state(1);
  // App keys the map by lens. Coordinates and the index are immutable for this mount.
  const { points, meta } = untrack(() => lens);
  const [x0, y0, x1, y1] = meta.bounds;
  const isNarrow = $derived(width < 560);
  const fit = $derived((isNarrow ? 0.68 : 0.84) * Math.min(width / (x1 - x0), height / (y1 - y0)));
  let transform = $state.raw(zoomIdentity);
  const cx = $derived((x0+x1)/2 + (transform.invertX(width/2) - width/2) / fit);
  const cy = $derived((y0+y1)/2 - (isNarrow ? (y1 - y0) * 0.11 : 0) - (transform.invertY(height/2) - height/2) / fit);
  const scale = $derived(fit * transform.k);
  const labelLevel = $derived(transform.k < 2 ? 0 : transform.k < 2 ** 2.2 ? 1 : transform.k < 2 ** 3.2 ? 2 : 3);
  const level = $derived(Math.min(labelLevel, 2)); // L3 finds finer extrema on the same L2 terrain.
  const X = (x) => width / 2 + (x - cx) * scale, Y = (y) => height / 2 - (y - cy) * scale;
  const px = (p) => X(points[p * 2]), py = (p) => Y(points[p * 2 + 1]);
  const cache = new Map();
  let painted = $state.raw(null), error = $state(""), cursor = $state.raw(null);

  $effect(() => {
    const key = `${variant}_L${level}`;
    error = "";
    if (cache.has(key)) { painted = cache.get(key); return; }
    const controller = new AbortController();
    loadTerrain(lens, key, controller.signal).then((out) => {
      if (controller.signal.aborted) return;
      cache.set(key, out);
      painted = out;
    }, (e) => { if (!controller.signal.aborted) error = String(e); });
    return () => controller.abort();
  });

  // Index all signed points once; hover and the fine-zoom dots only visit nearby cells.
  const G = 256, sx = G / (x1 - x0), sy = G / (y1 - y0);
  const col = (x) => Math.max(0, Math.min(G - 1, Math.floor((x - x0) * sx)));
  const row = (y) => Math.max(0, Math.min(G - 1, Math.floor((y - y0) * sy)));
  const buckets = Array.from({length: G * G}, () => []);
  for (let p = 0; p < points.length / 2; p++) buckets[row(points[2*p+1]) * G + col(points[2*p])].push(p);
  function visit(x, y, dx, dy, fn) {
    const r1 = row(y + dy), c0 = col(x - dx), c1 = col(x + dx);
    for (let r = row(y - dy); r <= r1; r++) for (let c = c0; c <= c1; c++)
      for (const p of buckets[r * G + c]) if (fn(p)) return;
  }

  // Selection and hover never redraw the terrain. Contour widths stay constant in screen pixels.
  $effect(() => {
    if (!painted || !canvas) return;
    const ratio = window.devicePixelRatio || 1, w = Math.round(width * ratio), h = Math.round(height * ratio);
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.drawImage(painted.canvas, X(x0), Y(y1), (x1 - x0) * scale, (y1 - y0) * scale);
    ctx.save();
    ctx.translate(X(0), Y(0));
    ctx.scale(scale, -scale);
    for (const [i, path] of painted.contours.entries()) {
      ctx.lineWidth = (i ? 1.4 : 0.8) / scale;
      ctx.strokeStyle = i ? "#172d39aa" : "#172d395f";
      ctx.stroke(path);
    }
    ctx.restore();
    if (level === 2) {
      let count = 0;
      ctx.fillStyle = "#172d3946";
      visit(cx, cy, width / (2 * scale), height / (2 * scale), (p) => {
        const x = px(p), y = py(p);
        if (x >= 0 && x <= width && y >= 0 && y <= height) {
          ctx.beginPath(); ctx.arc(x, y, 1.4, 0, 2 * Math.PI); ctx.fill(); count++;
        }
        return count >= 2000;
      });
    }
  });

  const selection = $derived(selected == null ? "" : prettyPin(pins.find((p) => p.point === selected)?.name)
    ?? `${JSON.stringify(lens.names[selected >> 1])} (${selected & 1 ? "−" : "+"})`);
  const measure = document.createElement("canvas").getContext("2d");
  measure.font = "600 13px system-ui, sans-serif";
  const selBox = $derived.by(() => {
    if (selected == null) return null;
    const sx = px(selected), sy = py(selected);
    const pw = Math.min(measure.measureText(`Selected: ${selection}`).width + 26, Math.min(width * 0.55, 440));
    const left = sx > width / 2, below = sy < 44;
    return { sx, sy, left, below, x0: left ? sx - pw - 10 : sx + 8, x1: left ? sx - 8 : sx + pw + 10, y0: below ? sy + 4 : sy - 34, y1: below ? sy + 36 : sy - 2 };
  });

  // Direct cartographic region callouts placed OUTSIDE each cluster's dots with leader lines and zero collisions.
  const regionTags = $derived.by(() => {
    if (isNarrow) return [];
    const pct = (arr, q) => {
      const s = arr.slice().sort((a, b) => a - b);
      return s[Math.min(s.length - 1, Math.max(0, Math.floor((s.length - 1) * q)))];
    };
    const out = [];
    const pinPts = pins.map((p) => [px(p.point), py(p.point)]);
    const overlapBox = (ax0, ax1, ay0, ay1, bx0, bx1, by0, by1) =>
      ax0 < bx1 && ax1 > bx0 && ay0 < by1 && ay1 > by0;
    const addCluster = (title, sub, items, preferOrder) => {
      if (items.length < 3 || width < 200 || height < 120) return;
      const xs = items.map((p) => px(p.point));
      const ys = items.map((p) => py(p.point));
      const cx0 = pct(xs, 0.5), cy0 = pct(ys, 0.5);
      const bx0 = pct(xs, 0.1), bx1 = pct(xs, 0.9), by0 = pct(ys, 0.1), by1 = pct(ys, 0.9);
      const w = Math.max(title.length * 7.2, (sub?.length ?? 0) * 5.6) + 20;
      const h = sub ? 32 : 20;
      const cands = [
        { k: "E", x: bx1 + w / 2 + 44, y: cy0 },
        { k: "W", x: bx0 - w / 2 - 44, y: cy0 },
        { k: "N", x: cx0, y: by0 - h / 2 - 38 },
        { k: "S", x: cx0, y: by1 + h / 2 + 38 },
        { k: "NE", x: bx1 + w / 2 + 38, y: by0 - h / 2 - 22 },
        { k: "SE", x: bx1 + w / 2 + 38, y: by1 + h / 2 + 22 },
        { k: "NW", x: bx0 - w / 2 - 38, y: by0 - h / 2 - 22 },
        { k: "SW", x: bx0 - w / 2 - 38, y: by1 + h / 2 + 22 },
        { k: "E2", x: bx1 + w / 2 + 62, y: cy0 - 38 },
        { k: "E3", x: bx1 + w / 2 + 62, y: cy0 + 38 },
        { k: "W2", x: bx0 - w / 2 - 62, y: cy0 - 38 },
        { k: "W3", x: bx0 - w / 2 - 62, y: cy0 + 38 },
      ];
      let best = null, bestScore = Infinity;
      for (const c of cands) {
        const x = Math.max(w / 2 + 12, Math.min(width - w / 2 - 12, c.x));
        const y = Math.max(h / 2 + 10, Math.min(height - h / 2 - 10, c.y));
        const rx0 = x - w / 2 - 4, rx1 = x + w / 2 + 4, ry0 = y - h / 2 - 4, ry1 = y + h / 2 + 4;
        let score = 0.15 * Math.hypot(x - cx0, y - cy0);
        const prefIdx = preferOrder.indexOf(c.k);
        if (prefIdx >= 0) score -= (preferOrder.length - prefIdx) * 18;
        // Avoid top-left zoom box, bottom-left zoomnote, bottom-right legend
        if (overlapBox(rx0, rx1, ry0, ry1, 0, 145, 0, 52)) score += 20000;
        if (overlapBox(rx0, rx1, ry0, ry1, 0, 130, height - 38, height)) score += 20000;
        if (overlapBox(rx0, rx1, ry0, ry1, width - 340, width, height - 60, height)) score += 20000;
        // Avoid Selected: callout and target ring
        if (selBox && overlapBox(rx0, rx1, ry0, ry1, selBox.x0 - 10, selBox.x1 + 10, selBox.y0 - 10, selBox.y1 + 10)) score += 15000;
        if (selBox && overlapBox(rx0, rx1, ry0, ry1, selBox.sx - 22, selBox.sx + 22, selBox.sy - 22, selBox.sy + 22)) score += 8000;
        // Avoid previously placed region tags
        for (const o of out) {
          if (overlapBox(rx0, rx1, ry0, ry1, o.x - o.w / 2 - 8, o.x + o.w / 2 + 8, o.y - o.h / 2 - 8, o.y + o.h / 2 + 8)) score += 15000;
        }
        // Avoid covering any dots on the map (and add a 16px buffer around dots for terrain coastline clearance)
        for (const [pxi, pyi] of pinPts) {
          if (pxi >= rx0 - 14 && pxi <= rx1 + 14 && pyi >= ry0 - 14 && pyi <= ry1 + 14) score += 400;
        }
        if (score < bestScore) { bestScore = score; best = { title, sub, x, y, w, h, ax: cx0, ay: cy0 }; }
      }
      if (best && bestScore < 12000) out.push(best);
    };
    const sidePref = (items) => {
      if (!items.length) return ["E", "W", "N", "S"];
      const mx = pct(items.map((p) => px(p.point)), 0.5);
      return mx >= width * 0.5 ? ["E", "NE", "SE", "E2", "E3", "S", "N", "W"] : ["W", "NW", "SW", "W2", "W3", "N", "S", "E"];
    };
    const namedPins = pins.filter((p) => p.name.startsWith("named "));
    const darkPosPins = pins.filter((p) => p.name.startsWith("Dark+"));
    const darkNegPins = pins.filter((p) => p.name.startsWith("Dark-"));
    const oscPins = pins.filter((p) => p.name.startsWith("Osc"));
    const hubPins = pins.filter((p) => /^(HubSink|HubSrc|AnsSink|MoralSink)\d/.test(p.name));
    const thinkPins = pins.filter((p) => /^(InfWait|InfGrow|ThinkOsc|SlowGrow|CovertThink|StealthAns)\d/.test(p.name));
    addCluster("ALIGNMENT & MORALITY", "honesty · evil · power · care", namedPins, sidePref(namedPins));
    addCluster("HUB & ANSWER SINKS", "asymmetric convergence attractors", hubPins, sidePref(hubPins));
    addCluster("INFINITE & THINK MODES", "wait loops · think vs answer", thinkPins, sidePref(thinkPins));
    addCluster("LATE-ONLY MODES", "strong later, weak next-token", darkPosPins, sidePref(darkPosPins));
    addCluster("ROTATIONAL MODES", "writes A, shifts toward B", oscPins, sidePref(oscPins));
    addCluster("LATE-REVERSING MODES", "cancels later, weak next-token", darkNegPins, sidePref(darkNegPins));
    return out;
  });

  const labels = $derived.by(() => {
    if (!painted) return [];
    // At overview zoom, use clean auto-labeled semantic cluster names when available instead of raw subword triplets.
    if (labelLevel === 0 && lens.clusters?.length) {
      const shown = [];
      for (const c of lens.clusters) {
        const x = X(c.x), y = Y(c.y);
        if (x < 24 || x > width - 24 || y < 24 || y > height - 24) continue;
        const text = c.label;
        const half = measure.measureText(text).width / 2 + 6;
        if (regionTags.some((t) => Math.abs(t.x - x) < t.w / 2 + half + 10 && Math.abs(t.y - y) < t.h / 2 + 16)) continue;
        if (shown.some((a) => Math.abs(a.x - x) < a.half + half + 8 && Math.abs(a.y - y) < 24)) continue;
        if (pins.some((p) => Math.abs(px(p.point) - x) < half + 8 && Math.abs(py(p.point) - y) < 13)) continue;
        if (selBox && (
          (x + half > selBox.x0 && x - half < selBox.x1 && y + 10 > selBox.y0 && y - 14 < selBox.y1) ||
          (Math.abs(selBox.sx - x) < half + 18 && Math.abs(selBox.sy - y) < 22)
        )) continue;
        shown.push({ kind: "cluster", text, half, x, y });
      }
      return shown;
    }
    const shown = [], remaining = [{peak:6, basin:3}, {peak:22, basin:10}, {peak:48, basin:18}, {peak:60, basin:30}][labelLevel];
    const key = labelLevel === 3 ? painted.key.replace(/_L2$/, "_L3") : painted.key;
    const candidates = (lens.landmarks[key] ?? lens.landmarks[painted.key]).slice().sort((a,b) => Math.abs(b.elevation) - Math.abs(a.elevation));
    for (const m of candidates) {
      const x = X(m.x), y = Y(m.y);
      if (!remaining[m.kind] || x < 0 || x > width || y < 0 || y > height) continue;
      const text = m.text;
      if (/cloud #|frontier #/i.test(text)) continue;
      const half = measure.measureText(text).width / 2 + 4;
      if (regionTags.some((t) => Math.abs(t.x - x) < t.w / 2 + half + 10 && Math.abs(t.y - (y - 10)) < t.h / 2 + 16)) continue;
      if (shown.some((a) => Math.abs(a.x - x) < a.half + half + 4 && Math.abs(a.y - y) < 23)) continue;
      if (pins.some((p) => Math.abs(px(p.point) - x) < half + 10 && Math.abs(py(p.point) - (y - 10)) < 14)) continue;
      if (selBox && (
        (x + half > selBox.x0 && x - half < selBox.x1 && y > selBox.y0 && y - 18 < selBox.y1) ||
        (Math.abs(selBox.sx - x) < half + 18 && Math.abs(selBox.sy - (y - 10)) < 20)
      )) continue;
      shown.push({ ...m, text, half, x, y: y - 10 });
      remaining[m.kind]--;
    }
    return shown;
  });
  // Magnetic demo-pin snap at overview/medium zoom (k < 4) so desktop clicks and phone taps easily hit dots.
  // Zooming in (k >= 4) or searching unlocks all individual vocabulary points.
  function hit([x, y], { click = false } = {}) {
    const snapDemosOnly = transform.k < 4;
    const pinR = click ? (snapDemosOnly ? 52 : 24) : (snapDemosOnly ? 44 : 18);
    let best = pinR * pinR, result = null;
    for (const pin of pins) {
      const d = (px(pin.point) - x) ** 2 + (py(pin.point) - y) ** 2;
      if (d < best) { best = d; result = { point: pin.point, pin: pin.name }; }
    }
    if (result || snapDemosOnly) return result;
    for (const m of labels) if (Math.abs(m.x - x) < m.half && Math.abs(m.y - y) < 9) return { point: m.point };
    best = 144;
    visit(cx + (x - width / 2) / scale, cy - (y - height / 2) / scale, 12 / scale, 12 / scale, (p) => {
      const d = (px(p) - x) ** 2 + (py(p) - y) ** 2;
      if (d < best) { best = d; result = { point: p }; }
    });
    return result;
  }
  const hoverHit = $derived(cursor ? hit(cursor, { click: false }) : null);
  const hovered = $derived(hoverHit ?? (selected != null ? { point: selected, pin: pins.find((p) => p.point === selected)?.name } : null));
  const gridRange = $derived(meta.grid_range?.[variant] ?? null);
  const allPositive = $derived(gridRange ? gridRange[0] >= 0 : false);
  const isHovering = $derived(Boolean(hoverHit));
  const hoverPin = $derived(hovered && (hovered.pin ?? pins.find((p) => p.point === hovered.point)?.name));

  const navigation = zoomBehavior().scaleExtent([0.5, 64]).clickDistance(4).duration(0)
    .on("zoom", (e) => { transform = e.transform; });
  const zoomAt = (by) => select(el).call(navigation.scaleBy, by);
  const reset = () => select(el).call(navigation.transform, zoomIdentity);
  // Recenter only on a new offscreen selection, never while the reader is panning.
  $effect(() => {
    const p = selected;
    if (p == null) return;
    untrack(() => {
      if (!el || width <= 1 || height <= 1) return;
      if (px(p) < 0 || px(p) > width || py(p) < 0 || py(p) > height)
        select(el).call(navigation.translateTo, transform.invertX(px(p)), transform.invertY(py(p)));
    });
  });
  onMount(() => {
    const surface = select(el).call(navigation)
      .on("pointermove.preview", (e) => { if (!e.buttons) cursor = pointer(e, el); })
      .on("pointerleave.preview", () => { cursor = null; })
      .on("click.select", (e) => {
        cursor = pointer(e, el);
        const u = hit(cursor, { click: true });
        if (u?.pin) onpin(u.pin); else if (u) onpick(u.point);
      });
    return () => surface.on(".zoom", null).on(".preview", null).on(".select", null);
  });
</script>

<div class="map">
  <div class="surface" role="application" aria-label="Lens map" bind:this={el} bind:clientWidth={width} bind:clientHeight={height}>
    <canvas bind:this={canvas}></canvas>
    <svg aria-hidden="true" width="100%" height="100%">
      {#each labels as m}<text class:cluster-lbl={m.kind === "cluster"} x={m.x} y={m.y} fill={m.kind === "basin" ? "#103c5c" : "#221910"}>{m.text}</text>{/each}
      {#each pins as pin}
        {@const dIdx = pin.point >> 1}
        {@const isEig = dIdx < meta.n_special || (meta.base_n_directions != null && dIdx >= meta.base_n_directions)}
        <circle cx={px(pin.point)} cy={py(pin.point)} r={isEig ? 4.4 : (transform.k < 2 ? 2.5 : 3.4)} fill={isEig ? "#0f2230" : "#1f3a4d"} fill-opacity={isEig ? 0.92 : 0.78} stroke="white" stroke-width={isEig ? 1.35 : 0.85} />
      {/each}
      {#if isHovering && hoverHit && hoverHit.point !== selected}
        <circle cx={px(hoverHit.point)} cy={py(hoverHit.point)} r="10.5" fill="rgba(15,92,110,0.14)" stroke="#0f5c6e" stroke-width="2" />
      {/if}
      {#each regionTags as tag}
        <line x1={tag.ax} y1={tag.ay} x2={tag.x} y2={tag.y} stroke="#163547" stroke-opacity="0.62" stroke-width="1.35" stroke-dasharray="3 2.5" />
        <circle cx={tag.ax} cy={tag.ay} r="3" fill="#ffffff" stroke="#163547" stroke-width="1.5" />
        <g class="region-tag" transform="translate({tag.x},{tag.y})">
          <rect x={-tag.w / 2} y={-tag.h / 2} width={tag.w} height={tag.h} rx="5" fill="rgba(255,255,255,0.95)" stroke="rgba(18,44,60,0.34)" stroke-width="1" />
          <text class="region-title" y={tag.sub ? -5 : 0}>{tag.title}</text>
          {#if tag.sub}<text class="region-sub" y="8">{tag.sub}</text>{/if}
        </g>
      {/each}
    </svg>
    {#if selected != null}
      {@const x = px(selected)}{@const y = py(selected)}
      {#if x >= 0 && x <= width && y >= 0 && y <= height}
        <div class="marker" class:left={x > width/2} class:below={y < 38} style:left="{x}px" style:top="{y}px">{#if !isNarrow}<span>Selected: {selection}</span>{/if}</div>
      {/if}
    {/if}
  </div>
  <div class="zoom"><button aria-label="Zoom in" onclick={() => zoomAt(2)}>+</button><button aria-label="Zoom out" onclick={() => zoomAt(0.5)}>−</button><button onclick={reset}>Reset</button></div>
  <div class="legend">
    {#if meta.coord_prefix?.includes("jpp-lenses") && gridRange}
      Elevation (next-token): lower <i style:background={landGradient}></i> higher
      <small>Large dots = broad modes · small dots = words &amp; concepts</small>
    {:else if allPositive}
      Elevation (long-term): lower <i style:background={landGradient}></i> higher
      <small>Large dots = broad modes · small dots = words &amp; concepts</small>
    {:else}
      Elevation (long-term): reverses <i class="bipolar-bar" style:background={legendGradient}><span>0</span></i> reinforces
      <small>Large dots = broad modes · small dots = words &amp; concepts</small>
    {/if}
  </div>
  <div class="zoomnote">{error || `Zoom: ${["overview", "medium", "fine", "local"][labelLevel]} · ${transform.k < 4 ? "snaps to demos" : "all words"}`}</div>
</div>
<div class="tip-slim" class:idle={!isHovering}>
  {#if isHovering && hovered}
    <strong>Snap preview ·&nbsp;</strong>{@html tooltip(hovered.point, hoverPin)}
  {:else if isNarrow}
    <span>Tap any dot to inspect · zoom in for all words</span>
  {:else}
    <span>Hover or tap near any dot to snap to a demo · zoom in or search to inspect single words</span>
  {/if}
</div>

<style>
  .tip-slim { height: 28px; line-height: 28px; padding: 0 1.2em; min-width: 0; max-width: 100%; font-size: 13px; color: #2b4454; border-bottom: 1px solid #dae3e4; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; background: #fafcfc; }
  .tip-slim.idle { color: #637a8a; }
  .surface, canvas, svg { position: absolute; inset: 0; width: 100%; height: 100%; }
  .surface { touch-action: none; user-select: none; cursor: crosshair; }
  .surface:active { cursor: grabbing; }
  canvas, svg { pointer-events: none; }
  text { font: italic 600 12.5px system-ui, sans-serif; text-anchor: middle; dominant-baseline: central; stroke: rgba(255,255,255,0.96); stroke-width: 3.6px; stroke-linejoin: round; paint-order: stroke; opacity: 0.93; }
  text.cluster-lbl { font: 600 12.5px system-ui, sans-serif; letter-spacing: 0.02em; stroke: rgba(255,255,255,0.98); stroke-width: 4px; opacity: 0.96; }
  .region-title { font: 700 11px/1 system-ui, sans-serif; letter-spacing: 0.08em; fill: #0d2b3b; stroke: rgba(255, 255, 255, 0.96); stroke-width: 4px; opacity: 1; }
  .region-sub { font: 500 10px/1 system-ui, sans-serif; fill: #355061; stroke: rgba(255, 255, 255, 0.96); stroke-width: 3.5px; opacity: 0.95; }
  .zoom { position: absolute; left: 10px; top: 8px; display: flex; background: #fffe; border: 1px solid #bfd0d3; border-radius: 5px; }
  .zoom button { font-size: 18px; padding: 3px 9px; min-width: 32px; }
  .zoom button:last-child { font-size: 13px; }
  .zoom button:hover { background: #eff6f5; }
  .marker { position: absolute; z-index: 2; pointer-events: none; }
  .marker::before { content: ""; position: absolute; inset: -10px; border: 3px solid #142530; border-radius: 50%; box-shadow: 0 0 0 2px white, inset 0 0 0 2px white; }
  .marker span { position: absolute; left: 16px; bottom: 12px; padding: 3px 8px; border-radius: 4px; color: white; background: #142530; box-shadow: 0 0 0 1.5px white, 0 2px 8px #0004; font: 600 13px/18px system-ui; white-space: nowrap; max-width: min(55vw, 440px); overflow: hidden; text-overflow: ellipsis; }
  .marker.left span { left: auto; right: 16px; }
  .marker.below span { top: 12px; bottom: auto; }
</style>
