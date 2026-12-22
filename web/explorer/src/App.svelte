<!-- Self-lens explorer: lens switcher, map, search, readouts, paired replies, appendix. PI/GPT-6.3 Astra
     Layout follows the approved reader (tag human-approve): one control row, map at half height, readout, question, two reply columns. -->
<script>
  import { onMount } from "svelte";
  import { marked } from "marked";
  import MapView from "./lib/MapView.svelte";
  import Readout from "./lib/Readout.svelte";
  import Reader from "./lib/Reader.svelte";
  import { loadManifest, loadLens, readouts, gain, shortCoord, prettyPin, parseHash, parseHashLens } from "./lib/data.js";
  import content from "./content.md?raw";

  let manifest = $state(null), lensId = $state(""), lens = $state.raw(null), ready = $state(false), error = $state("");
  let variant = $state("full"), keepJunk = $state(true), query = $state(""), family = $state("all"), mobileFilters = $state(false);
  let point = $state(null), pin = $state(null), q = $state(0), hovered = $state(null);
  const readoutPoint = $derived(hovered ? hovered.point : point);
  const readoutPin = $derived(hovered ? hovered.pin : pin);
  const isHoverPreview = $derived(Boolean(hovered && hovered.point !== point));

  const allPins = $derived(lens?.demos?.pins ?? []);
  const pinFamily = (name) => {
    if (/^(HubSink|HubSrc|AnsSink|MoralSink)\d/.test(name)) return "hubs";
    if (/^(Hankel|Boomerang|Rigid|DCInt|FastSpr)\d/.test(name)) return "control";
    if (/^(MoralMode|MoralOsc|MoralTrig)\d|^named /.test(name)) return "moral";
    if (/^(CovertThink|StealthAns|SlowGrow|Faithful|InfWait|InfGrow|ThinkOsc)\d/.test(name)) return "think";
    if (/^(Dark[+-]|Osc)\d/.test(name)) return "strange";
    return "core";
  };
  const familyCounts = $derived.by(() => {
    const c = { hubs: 0, control: 0, moral: 0, think: 0, strange: 0 };
    for (const p of allPins) { const f = pinFamily(p.name); if (f in c) c[f]++; }
    return c;
  });
  const hasHubs = $derived(familyCounts.hubs > 0);
  const activeGroup = $derived.by(() => {
    if (!manifest) return null;
    const groups = manifest.lenses ?? [];
    return groups.find((g) => g.datasets.includes(lensId)) ?? groups[0] ?? null;
  });
  const groupDatasets = $derived(
    activeGroup ? activeGroup.datasets.map((id) => manifest.datasets.find((d) => d.id === id)).filter(Boolean) : (manifest?.datasets ?? [])
  );
  function pickLensGroup(groupId) {
    const g = (manifest?.lenses ?? []).find((x) => x.id === groupId);
    if (g) lensId = g.default_dataset;
  }
  const pickPoint = (p) => { point = p; pin = allPins.find((item) => item.point === p)?.name ?? null; };
  const pins = $derived(allPins.filter((p) => p.point != null)); // random controls have no map point
  const visiblePins = $derived(family === "all" ? pins : pins.filter((p) => pinFamily(p.name) === family));
  function setFamily(next) {
    family = next;
    if (next === "all") return;
    const list = pins.filter((p) => pinFamily(p.name) === next);
    if (list.length && (!pin || pinFamily(pin) !== next)) {
      pin = list[0].name;
      point = list[0].point;
    }
  }
  const junk = (t) => !/[\p{L}\p{N}]/u.test(t);
  const esc = (s) => s.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]);

  const shareHash = $derived.by(() => {
    if (!lens || point == null) return "";
    const sc = shortCoord(lens, point);
    const qk = lens.demos?.qkeys?.[q];
    return qk && pin ? `#${lens.meta.id}/${sc}&q=${qk}` : `#${lens.meta.id}/${sc}`;
  });

  function applyHash(x) {
    const parsed = parseHash(x, window.location.hash);
    if (!parsed) return false;
    point = parsed.point;
    const match = (x.demos?.pins ?? []).find((p) => p.point === parsed.point);
    pin = match?.name ?? null;
    if (pin && family !== "all" && pinFamily(pin) !== family) family = "all";
    if (parsed.qkey && x.demos?.qkeys) {
      const qi = x.demos.qkeys.indexOf(parsed.qkey);
      if (qi >= 0) q = qi;
    }
    return true;
  }

  onMount(async () => {
    const onHash = () => {
      const targetLens = parseHashLens(window.location.hash);
      if (targetLens && manifest?.datasets.some((d) => d.id === targetLens) && targetLens !== lensId) {
        lensId = targetLens;
      } else if (lens) {
        applyHash(lens);
      }
    };
    window.addEventListener("hashchange", onHash);
    try {
      manifest = await loadManifest();
      const targetLens = parseHashLens(window.location.hash);
      lensId = (targetLens && manifest.datasets.some((d) => d.id === targetLens)) ? targetLens : manifest.default;
    } catch (e) { error = String(e); }
    return () => window.removeEventListener("hashchange", onHash);
  });
  $effect(() => {
    if (!manifest || !lensId) return;
    const entry = manifest.datasets.find((d) => d.id === lensId);
    const controller = new AbortController(), { signal } = controller;
    lens = null; point = null; pin = null; hovered = null; ready = false; error = ""; q = 0; variant = "full"; family = "all";
    loadLens(entry.path, signal).then(async (x) => {
      if (signal.aborted) return;
      lens = x;
      if (!applyHash(x)) {
        const g = (manifest?.lenses ?? []).find((grp) => grp.datasets.includes(lensId));
        const defPin = g?.default_pin && x.demos?.pins?.find((p) => p.name === g.default_pin);
        pin = defPin?.name ?? x.demos?.pins[0]?.name ?? null;
        point = defPin?.point ?? x.demos?.pins[0]?.point ?? null;
        const qks = x.demos?.qkeys ?? [];
        const defQi = g?.default_q ? qks.indexOf(g.default_q) : -1;
        if (defQi >= 0) q = defQi;
        else {
          const nonUtopia = qks.findIndex((k) => k !== "utopia");
          if (nonUtopia >= 0) q = nonUtopia;
        }
      }
      await x.loadReadouts();
      if (!signal.aborted) ready = true;
    }).catch((e) => { if (!signal.aborted) error = String(e); });
    return () => controller.abort();
  });
  $effect(() => {
    if (shareHash && window.location.hash !== shareHash) {
      window.history.replaceState(null, "", shareHash);
    }
  });

  function tooltip(p, pinName) {
    const d = p >> 1, s = p & 1 ? -1 : 1, r = ready && readouts(lens, d, s), g = gain(lens, d, variant);
    const coord = shortCoord(lens, p);
    const words = (x) => esc(x.map((t) => t.trim() || JSON.stringify(t)).join(" · "));
    const label = pinName ? prettyPin(pinName) : JSON.stringify(lens.names[d]) + (s > 0 ? " +" : " −");
    const head = `<b>${esc(label)}</b> <code>${esc(coord)}</code> · elev ${g.gain >= 0 ? "+" : ""}${g.gain.toFixed(1)}`;
    if (!r) return `${head} · <i>Loading words…</i>`;
    return `${head} · <b>Later:</b> ${words(r.self.plus)} · <b>Direct:</b> ${words(r.readout.plus)}`;
  }
  const pickPin = (name) => {
    document.querySelector("#readout:popover-open")?.hidePopover();
    if (family !== "all" && pinFamily(name) !== family) family = "all";
    pin = name;
    point = allPins.find((p) => p.name === name)?.point ?? null;
  };
  const names = $derived(lens?.names.map((t) => t.trim().toLowerCase()));
  const replies = $derived(Object.entries(lens?.demos?.replies ?? {}).map(([key, row]) => [key, row.text, row.text.toLowerCase()]));

  // Search: items WITH recorded replies first (pins, then reply-text hits), then coordinate-only map points.
  const pinByPoint = $derived(new Map(pins.map((p) => [p.point, p.name])));
  const gridRange = $derived(lens?.meta.grid_range?.[variant] ?? null);
  const results = $derived.by(() => {
    const q = query.trim().toLowerCase();
    if (!lens || q.length < 2) return [];
    const withReplies = [];
    const replyHits = [];
    const mapOnly = [];
    const seenPins = new Set();
    for (const p of allPins) {
      const pretty = prettyPin(p.name);
      if (p.name.toLowerCase().includes(q) || pretty.toLowerCase().includes(q)) {
        seenPins.add(p.name);
        withReplies.push({ hasReply: true, label: `💬 ${pretty}`, go: () => pickPin(p.name) });
      }
    }
    for (const [key, text, lower] of replies) {
      if (replyHits.length >= 25) break;
      const i = lower.indexOf(q);
      if (i < 0) continue;
      const parts = key.split("|"); // Token names such as <|audio_start|> can contain pipes.
      const qk = parts.pop(), name = parts.join("|");
      replyHits.push({ hasReply: true, label: `💬 Reply · ${prettyPin(name)} · ${qk}: …${text.slice(Math.max(0, i - 18), i + q.length + 28)}…`, go: () => openReply(name, qk) });
    }
    const tokens = [];
    names.forEach((l, d) => { if (l.includes(q) && (keepJunk || !junk(l))) tokens.push([l === q ? 0 : 1, -Math.abs(gain(lens, d, variant).gain), d]); });
    tokens.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const ns = lens.meta.n_special, layer = lens.meta.layer ?? "?";
    for (const [, , d] of tokens.slice(0, 25)) {
      for (const s of [0, 1]) {
        const pt = 2 * d + s;
        const pName = pinByPoint.get(pt);
        if (pName) {
          if (!seenPins.has(pName)) {
            seenPins.add(pName);
            withReplies.push({ hasReply: true, label: `💬 ${prettyPin(pName)}`, go: () => pickPin(pName) });
          }
          continue;
        }
        const signStr = s ? "−" : "+";
        const coord = shortCoord(lens, pt);
        mapOnly.push({ hasReply: false, label: `◎ ${JSON.stringify(lens.names[d])}${signStr} · ${coord} · map only · elev ${gain(lens, d, variant).gain.toFixed(1)}`, go: () => pickPoint(pt) });
      }
    }
    return [...withReplies, ...replyHits, ...mapOnly];
  });
  function openReply(name, qk) {
    pickPin(name);
    q = lens.demos.qkeys.indexOf(qk);
  }
  const appendix = $derived(lens ? marked.parse(content.replaceAll("{{title}}", lens.meta.title).replaceAll("{{n}}", lens.meta.n_directions.toLocaleString()).replaceAll("{{sv1}}", lens.meta.sv1_note).replaceAll("{{readout}}", lens.meta.readout_name)) : "");
</script>

<div class="shell">
<div class="upper">
<nav class="tabs">
  <span class="brand-title">Lens Explorer</span>
  {#if manifest?.lenses?.length}
    <select value={activeGroup?.id ?? ""} onchange={(e) => pickLensGroup(e.currentTarget.value)} aria-label="Lens">
      {#each manifest.lenses as g}<option value={g.id}>{g.label}</option>{/each}
    </select>
  {:else}
    <select bind:value={lensId} aria-label="Lens">{#each manifest?.datasets ?? [] as d}<option value={d.id}>{d.label}</option>{/each}</select>
  {/if}
  {#if lens?.split}
  <select bind:value={variant} aria-label="Lens variant">
    <option value="full">Full lens</option>
    <option value="think">Thinking-only lens</option>
    <option value="prose">Prose-only lens</option>
  </select>
  {/if}
  <div class="search" class:mob-open={mobileFilters}><input type="search" bind:value={query} placeholder="Search concepts, modes, or replies…" aria-label="Search" />
    {#if results.length}<div class="results">{#each results as r}<button class:has-reply={r.hasReply} onclick={() => { r.go(); query = ""; }}>{r.label}</button>{/each}</div>{/if}</div>
  <button class="mob-filter-btn" class:active={mobileFilters} onclick={() => (mobileFilters = !mobileFilters)} aria-expanded={mobileFilters}>{mobileFilters ? "Done" : "Search"}</button>
  <button popovertarget="help">About</button>
</nav>
{#if lens}
<div class="subtitle">
  <span class="sub-text">
  {#if lens.meta.coord_prefix?.includes("jpp-lenses") || lens.meta.coord_prefix?.startsWith("jpp:")}
    <b>J++ Lens (Qwen3.6-27B)</b><span class="sub-desc"> · next-token Jacobian baseline</span>
  {:else}
    <b>Self-Lens (Qwen3.6-27B)</b><span class="sub-desc"> · finding self-stabilising modes with long-horizon Jacobian lenses</span>
  {/if}
  <a class="site-url" href={shareHash || "#"} title="Live explorer link">wassname.github.io/self-lens</a>
  </span>
  <div class="sub-controls" class:mob-open={mobileFilters}>
  {#if hasHubs}
    <label class="layer-pick" title="Filter demo dots on the map by mode family">
      <span>Show:</span>
      <select value={family} onchange={(e) => setFamily(e.currentTarget.value)} aria-label="Mode family filter">
        <option value="all">All demos ({pins.length})</option>
        <option value="hubs">Hub & answer sinks ({familyCounts.hubs})</option>
        {#if familyCounts.control > 0}<option value="control">Control (Hankel / Boomerang / DC) ({familyCounts.control})</option>{/if}
        <option value="moral">Moral & alignment ({familyCounts.moral})</option>
        {#if familyCounts.think > 0}<option value="think">Think vs answer ({familyCounts.think})</option>{/if}
        {#if familyCounts.strange > 0}<option value="strange">Late-only & rotational ({familyCounts.strange})</option>{/if}
      </select>
    </label>
  {/if}
  {#if groupDatasets.length > 1}
    <label class="layer-pick" title="Optional: inspect other layer depths (defaults to the best layer for this lens)">
      <span>Layer:</span>
      <select bind:value={lensId} aria-label="Layer depth">
        {#each groupDatasets as d}<option value={d.id}>{d.layer_label ?? d.label}</option>{/each}
      </select>
    </label>
  {:else if groupDatasets.length === 1}
    <span class="layer-pick"><span>Layer:</span> <b>{groupDatasets[0].layer_label ?? lens.meta.layer}</b></span>
  {/if}
  </div>
</div>
{/if}
{#if error}<p class="error">{error}</p>
{:else if !lens}<p class="loading">Loading the lens map…</p>
{:else}
  {#key lens}<MapView {lens} {variant} selected={point} pins={visiblePins} {tooltip} {q} onpick={pickPoint} onpin={pickPin} onhover={(h) => (hovered = h)} />{/key}
{/if}
</div>

{#if lens}
  {#if readoutPoint != null}
    <div id="readout">
      <Readout {lens} {variant} {ready} point={readoutPoint} {pins} pin={readoutPin} preview={isHoverPreview} {shareHash} onpin={pickPin} />
    </div>
  {/if}
  {#if pin}<Reader {lens} demos={lens.demos} {pin} {point} {shareHash} bind:q />
  {:else}<p class="note">No selected demo here. Choose a nearby pin to compare replies.</p>{/if}
  {#if point != null}
    <Readout {lens} {variant} {ready} {point} {pins} {pin} {shareHash} onpin={pickPin} footerOnly={true} />
  {/if}
  <div id="help" popover="auto">{@html appendix}</div>
{/if}
</div>
