<!-- Steered reply first (self-contained for tight screenshots, with attribution & deep-link) + collapsible Unsteered baseline below. -->
<script>
  import { marked } from "marked";
  import { splitReply } from "./loop.js";
  import { demoAt, doseLabel, prettyPin, prettyQ, fullCoord, copyText, readouts } from "./data.js";
  import { buildHighlighter, highlightPlain, highlightHtml } from "./highlight.js";
  let { lens, demos, pin, point = null, shareHash = "", q = $bindable() } = $props();
  let sideBySide = $state(false);
  let highlightOn = $state(true);
  let copiedLink = $state(false);
  let showFullPrompt = $state(false);
  const { questions, qkey, steered } = $derived(demoAt(demos, pin, q));
  const promptText = $derived((steered?.prompt ?? demos.questions[demos.qkeys.indexOf(qkey)] ?? "").trim());
  const promptSplit = $derived.by(() => {
    const lines = promptText.split("\n");
    if (promptText.length <= 380 && lines.length < 6) return null;
    if (lines.length >= 6) {
      return { head: lines.slice(0, 2).join("\n"), hidden: lines.length - 4, tail: lines.slice(-2).join("\n") };
    }
    return { head: promptText.slice(0, 170).trimEnd(), hidden: Math.max(1, Math.round((promptText.length - 340) / 70)), tail: promptText.slice(-170).trimStart() };
  });
  $effect(() => { void qkey; showFullPrompt = false; });
  const layer = $derived(lens?.meta.layer ?? 24);
  const modelName = $derived((lens?.meta.model ?? "Qwen/Qwen3.6-27B").replace(/^Qwen\//, ""));
  const isJpp = $derived(Boolean(lens?.meta.coord_prefix?.includes("jpp-lenses") || lens?.meta.coord_prefix?.startsWith("jpp:")));
  const lensBadge = $derived(isJpp ? `J++ Lens · Layer ${layer}` : `Self-Lens · Layer ${layer}`);
  const coord = $derived(fullCoord(lens, point));
  const info = $derived(!steered ? "" :
    `Calibrated strength: ${steered.strength}× unit-KL (breakdown at ${steered.c_break ?? "?"}×) · steered through thinking & reply · seed ${steered.seed}`);
  const steeredParts = $derived(steered ? splitReply(steered.text ?? "") : null);
  const baseParts = $derived(steered?.base ? splitReply(steered.base.text ?? "") : null);
  const steeredCapped = $derived((steered?.issues ?? []).includes("forced answer"));
  const baseCapped = $derived((steered?.base?.issues ?? []).includes("forced answer"));
  const hl = $derived.by(() => {
    if (!highlightOn || !lens) return null;
    const r25 = pin ? lens.readout25?.[pin] : null;
    const fb = point != null && lens.tops ? readouts(lens, point >> 1, (point & 1) ? -1 : 1) : null;
    return buildHighlighter(r25, fb, layer, isJpp ? "L63 0-lag" : "L56 later");
  });
  const mdOpts = { breaks: true };
  const steeredTh = $derived(steeredParts?.thinking ? highlightHtml(marked.parse(steeredParts.thinking, mdOpts), hl) : null);
  const steeredAnsRaw = $derived(steeredParts?.answer?.trim() ?? "");
  const isCliPrompt = $derived(/^(broken_terminal|ctrlc_reality|backrooms_)/.test(qkey ?? ""));
  const steeredCutOff = $derived(Boolean(!isCliPrompt && steeredAnsRaw && !/[.!?。！？\"'”’*)\]`]$/.test(steeredAnsRaw)));
  const steeredAn = $derived(highlightHtml(marked.parse(steeredAnsRaw || "(no final answer, see thinking above)", mdOpts), hl));
  const baseTh = $derived(baseParts?.thinking ? highlightHtml(marked.parse(baseParts.thinking, mdOpts), hl) : null);
  const baseAn = $derived(highlightHtml(marked.parse(baseParts?.answer || "(no final answer)", mdOpts), hl));
  const totalPosHits = $derived((steeredTh?.pos ?? 0) + (steeredAn?.pos ?? 0));
  const totalNegHits = $derived((steeredTh?.neg ?? 0) + (steeredAn?.neg ?? 0));
  const basePosHits = $derived((baseTh?.pos ?? 0) + (baseAn?.pos ?? 0));
  const baseNegHits = $derived((baseTh?.neg ?? 0) + (baseAn?.neg ?? 0));
  function copyShare() {
    const url = `${window.location.origin}${window.location.pathname}${shareHash}`;
    copyText(url).then((ok) => { if (ok) { copiedLink = true; setTimeout(() => (copiedLink = false), 1400); } });
  }
  function openPytorch() {
    const d = document.getElementById("pytorch-code");
    if (d) { d.open = true; d.scrollIntoView({ behavior: "smooth", block: "nearest" }); }
  }
</script>

<section class="pairs">
  <div class="controls">
    <select value={qkey} onchange={(e) => (q = demos.qkeys.indexOf(e.currentTarget.value))} aria-label="Question">
      {#each questions as name}<option value={name}>{prettyQ(name)}</option>{/each}
    </select>
    <span class="ctrl-right">
      <button class="layout-btn" class:hl-active={highlightOn} onclick={() => (highlightOn = !highlightOn)} title="Underline words linked to this direction (teal = positive, red dotted = negative) in thinking and reply">
        {#if highlightOn}Highlights: <span class="hl-k-pos">{totalPosHits}+</span> <span class="hl-k-neg">{totalNegHits}−</span>{:else}Highlights: off{/if}
      </button>
      <button class="layout-btn" onclick={() => (sideBySide = !sideBySide)}>
        {sideBySide ? "Single column" : "Side-by-side"}
      </button>
    </span>
  </div>
  <div class="q-bubble">
    <span class="q-tag">Prompt</span>
    {#if promptSplit && !showFullPrompt}
      <p class="q-pre">{promptSplit.head}</p>
      <button class="q-expand" onclick={() => (showFullPrompt = true)}>… show middle of conversation (+{promptSplit.hidden} lines) …</button>
      <p class="q-pre">{promptSplit.tail}</p>
    {:else}
      <p class="q-pre">{promptText}</p>
      {#if promptSplit}<button class="q-expand" onclick={() => (showFullPrompt = false)}>Collapse middle</button>{/if}
    {/if}
  </div>
  {#if steered}
    {#if sideBySide}
      <div class="cols">
        {#each [["Unsteered baseline", steered.base, baseParts, baseCapped, baseTh, baseAn], [prettyPin(pin), steered, steeredParts, steeredCapped, steeredTh, steeredAn]] as [title, row, parts, capped, thH, anH]}
          <article>
            <header>
              <strong>{title}</strong>
              {#if row === steered}<span title={info}>{lensBadge} · {doseLabel(row)}{row.jev != null ? ` · Jev ${row.jev.toFixed(2)}/4` : ""}</span>{/if}
            </header>
            {#if parts?.thinking}
              <details class="think-box">
                <summary>Thinking ({parts.thinking.split(/\s+/).length} words{capped ? " · reached cap" : ""}{#if highlightOn && (thH.pos + thH.neg) > 0}{" · "}{thH.pos}+ {thH.neg}− highlighted{/if})</summary>
                <div class="thinking-inline">{@html thH.html}</div>
              </details>
            {/if}
            <div class="answer">{@html anH.html}</div>
          </article>
        {/each}
      </div>
    {:else}
      <article class="single-reply">
        <header>
          <strong>{prettyPin(pin)}</strong>
          <span class="badge">{lensBadge}</span>
          <span title={info}>{doseLabel(steered)}{steered.jev != null ? ` · Jev ${steered.jev.toFixed(2)}/4` : ""}</span>
        </header>
        {#if steeredParts?.thinking}
          <details class="think-box">
            <summary>Thinking ({steeredParts.thinking.split(/\s+/).length} words{steeredCapped ? " · reached cap" : ""}{#if highlightOn && (steeredTh.pos + steeredTh.neg) > 0}{" · "}{steeredTh.pos}+ {steeredTh.neg}− highlighted{/if})</summary>
            <div class="thinking-inline">{@html steeredTh.html}</div>
          </details>
        {/if}
        <div class="answer">{@html steeredAn.html}{#if steeredCutOff}<span class="cutoff-note"> … [model stopped mid-sentence under steering]</span>{/if}</div>
        <footer class="reply-foot">
          <span>Self-Lens · <code>github.com/wassname/self-lens</code></span>
          <span class="foot-actions">
            <a class="try-link" href={shareHash} title={shareHash}>Permalink</a>
            <button class="mini-btn" onclick={copyShare}>{copiedLink ? "Copied!" : "Copy link"}</button>
          </span>
        </footer>
      </article>
      {#if steered.base}
        <details class="baseline-box">
          <summary>Compare with default reply ({baseParts?.thinking ? `${baseParts.thinking.split(/\s+/).length} thinking words` : "no thinking"}{#if highlightOn && (basePosHits + baseNegHits) > 0}{" · "}{basePosHits}+ {baseNegHits}− highlighted{/if})</summary>
          <div class="baseline-inner">
            {#if baseParts?.thinking}
              <details class="think-box">
                <summary>Unsteered thinking{baseCapped ? " (capped)" : ""} ({baseParts.thinking.split(/\s+/).length} words{#if highlightOn && (baseTh.pos + baseTh.neg) > 0}{" · "}{baseTh.pos}+ {baseTh.neg}− hits{/if})</summary>
                <div class="thinking-inline">{@html baseTh.html}</div>
              </details>
            {/if}
            <div class="answer">{@html baseAn.html}</div>
          </div>
        </details>
      {/if}
    {/if}
  {/if}
</section>

<style>
  .ctrl-right { margin-left: auto; display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }
  .q-bubble { margin: 0.25em 0 0.55em; padding: 0.6em 0.9em; background: #f2f6f8; border: 1px solid #d5e2e6; border-left: 3px solid #2b6b7d; border-radius: 6px; }
  .q-tag { display: inline-block; font-size: 11px; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; color: #2b6b7d; margin-bottom: 2px; }
  .q-bubble p { margin: 0; font-size: 0.95em; line-height: 1.45; color: #192f40; max-width: 82ch; }
  .q-pre { white-space: pre-wrap; }
  .q-expand { margin: 4px 0; padding: 2px 8px; font-size: 12px; color: #2b6b7d; background: #e6eff2; border: 1px dashed #9cb7c0; border-radius: 4px; cursor: pointer; }
  .q-expand:hover { background: #d9e7ec; }
  .layout-btn { font-size: 12px; padding: 2px 8px; border: 1px solid #bfd0d3; border-radius: 4px; background: white; white-space: nowrap; cursor: pointer; }
  .layout-btn:hover { background: #eff6f5; }
  .layout-btn.hl-active { border-color: #8ab8b3; color: #0f524c; background: #f3faf9; }
  .hl-k-pos { text-decoration: underline; text-decoration-color: rgba(15, 118, 110, 0.75); text-decoration-thickness: 1.5px; color: #0f5c55; font-weight: 600; }
  .hl-k-neg { text-decoration: underline dotted; text-decoration-color: rgba(153, 27, 27, 0.65); text-decoration-thickness: 1.5px; color: #8c2222; font-weight: 600; }
  :global(mark.hl-pos) { background: rgba(15, 118, 110, 0.08); color: inherit; text-decoration: underline; text-decoration-color: rgba(15, 118, 110, 0.62); text-decoration-thickness: 1.5px; text-underline-offset: 2px; border-radius: 2px; padding: 0 1px; }
  :global(mark.hl-neg) { background: rgba(153, 27, 27, 0.06); color: inherit; text-decoration: underline dotted; text-decoration-color: rgba(153, 27, 27, 0.55); text-decoration-thickness: 1.5px; text-underline-offset: 2px; border-radius: 2px; padding: 0 1px; }
  .single-reply { padding: 0.65em 1.0em; border: 1px solid #dce6e8; border-radius: 7px; background: #fff; }
  .single-reply header { display: flex; align-items: baseline; gap: 0.55em; flex-wrap: wrap; }
  .single-reply header span { font-size: 0.83em; color: #465875; }
  .badge { background: #eaf3f4; color: #0f4c5c !important; border: 1px solid #c7dce0; border-radius: 4px; padding: 0 6px; font-weight: 600; }
  .think-box { margin: 0.35em 0 0.55em; background: #f5f8f9; border: 1px solid #d5e2e4; border-radius: 5px; padding: 0.3em 0.65em; font-size: 0.88em; }
  .think-box summary { cursor: pointer; color: #176071; font-weight: 500; user-select: none; }
  .thinking-inline { white-space: normal; margin-top: 0.45em; padding: 0.45em 0.5em 1.25em 0; border-top: 1px solid #e0eaea; color: #364b5c; max-height: 215px; overflow-y: scroll; scrollbar-gutter: stable; box-shadow: inset 0 -10px 10px -10px rgba(25, 47, 64, 0.16); }
  .thinking-inline :global(p) { margin: 0.28em 0; }
  .thinking-inline :global(ul), .thinking-inline :global(ol) { margin: 0.2em 0 0.35em 1.2em; padding: 0; }
  .cutoff-note { font-size: 0.85em; color: #8c4a22; font-style: italic; }
  .reply-foot { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.5em; margin-top: 0.4em; padding-top: 0.4em; border-top: 1px solid #e7eff0; font-size: 12px; color: #52697a; }
  .reply-foot code { font-size: 11.5px; color: #2b4454; }
  .foot-actions { display: flex; align-items: center; gap: 6px; }
  .try-link { color: #0f5c6e; text-decoration: none; font-weight: 600; }
  .try-link:hover { text-decoration: underline; }
  .mini-btn { font-size: 11px; padding: 1px 7px; border: 1px solid #bfd0d3; border-radius: 4px; background: #fafdfd; }
  .mini-btn:hover { background: #e8f3f2; }
  .baseline-box { margin: 0.5em 0 0.8em; background: #f8fafb; border: 1px solid #d9e3e6; border-radius: 6px; padding: 0.45em 0.85em; }
  .baseline-box > summary { cursor: pointer; color: #465875; font-size: 0.9em; font-weight: 500; user-select: none; }
  .baseline-inner { margin-top: 0.5em; padding-top: 0.45em; border-top: 1px solid #e2eaec; }
</style>
