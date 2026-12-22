<!-- Readouts, gain and the PyTorch snippet for one signed map point (any token, not only pins). PI/GPT-6.3 Astra -->
<script>
  import { readouts, gain, splitVariant, prettyPin, shortCoord, fullCoord, copyText } from "./data.js";
  let { lens, variant, ready, point, pins, pin = null, shareHash = "", onpin, footerOnly = false, preview = false } = $props();
  let copied = $state(false);
  let copiedCoord = $state(false);
  let copiedLink = $state(false);
  let copiedBib = $state(false);
  let showAll25 = $state(false);
  const BIBTEX = `@software{clark2026selflens,
  author  = {Clark, Michael J.},
  title   = {Self-Lens: Long-Lag Jacobian Lenses for Mapping Self-Steering Modes in Reasoning Models},
  year    = {2026},
  url     = {https://github.com/wassname/self-lens},
  note    = {Interactive explorer: https://wassname.github.io/self-lens/}
}`;
  function copyBib() {
    copyText(BIBTEX).then((ok) => { if (ok) { copiedBib = true; setTimeout(() => (copiedBib = false), 1400); } });
  }

  const d = $derived(point >> 1), sign = $derived(point & 1 ? -1 : 1);
  const signStr = $derived(sign > 0 ? "+" : "-");
  const isTok = $derived(d >= lens.meta.n_special);
  const tokId = $derived(isTok ? d - lens.meta.n_special : null);
  const layer = $derived(lens.meta.layer ?? 24);
  const isJpp = $derived(Boolean(lens.meta.coord_prefix?.includes("jpp-lenses") || lens.meta.coord_prefix?.startsWith("jpp:")));
  const xy = $derived([lens.points[2 * point], lens.points[2 * point + 1]]);
  const shortC = $derived(shortCoord(lens, point));
  const coord = $derived(fullCoord(lens, point));
  const pinMatch = $derived(pin ?? pins.find((p) => p.point === point)?.name ?? null);
  const r25 = $derived(pinMatch ? lens.readout25?.[pinMatch] ?? null : null);
  const rawName = $derived(isJpp ? lens.names[d].replace(/^Self /, "Mode ") : lens.names[d]);
  const name = $derived(pinMatch ? prettyPin(pinMatch) : `${JSON.stringify(rawName)} (${sign > 0 ? "+" : "−"})`);
  const gNow = $derived(gain(lens, d, variant));
  const gridRange = $derived(lens.meta.grid_range?.[variant] ?? null);
  const r = $derived(ready ? readouts(lens, d, sign) : null);
  const laterTokens = $derived(r ? r.self : null);
  const near = $derived(
    pins
      .filter((p) => p.point !== point && !p.name.startsWith("Random"))
      .map((p) => [Math.hypot(lens.points[2 * p.point] - lens.points[2 * point], lens.points[2 * p.point + 1] - lens.points[2 * point + 1]), p.name])
      .sort((a, b) => a[0] - b[0]).slice(0, 4).map((x) => x[1]),
  );
  const fmt = (x) => `${x.gain.toFixed(1)} ± ${x.se.toFixed(1)}`;
  const fmtTok = (t) => {
    if (t.includes("\ufffd")) return "[byte]";
    const s = t.trim();
    return s ? s : JSON.stringify(t);
  };
  const show = (tokens) => tokens.map(fmtTok).join(" · ");
  const snippet = $derived(`# Hardware: Qwen3.6-27B in bf16 needs ~55 GB VRAM (1x A100-80GB, H100, H200, or RTX PRO 6000
# on Modal, Vast.ai, RunPod, or Colab Pro+; or pass load_in_4bit=True via bitsandbytes for 24 GB).
import re, torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

COORD = "${coord}"  # <-- paste any full lens URI coordinate here
ALPHA = ${(lens.demos?.alpha ?? 40).toFixed(1)}  # steering strength (calibrated 0.67x breakdown dose)

# Load model and resolve COORD (<hf_repo>[@ver|:subpath]#L<layer>:<dir>) into unit vector v
model_id = "${lens.meta.model ?? "Qwen/Qwen3.6-27B"}"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")
lens_uri, tag = COORD.removeprefix("hf:").split("#")
layer = int(re.search(r"L(\\d+):", tag).group(1))
if ":tok:" in tag:
    s, tid = re.search(r":tok:([+-])(\\d+)", tag).groups()
    J_L = torch.load(hf_hub_download("koayon/jpp-lenses", "qwen3.6-27b/lens.pt"), weights_only=True)["parameters"]["jacobians"][layer].float()
    W_U, nw = model.lm_head.weight.detach().float().cpu(), model.model.norm.weight.detach().float().cpu()
    v = (1 if s == "+" else -1) * torch.nn.functional.normalize(((W_U[int(tid)] - W_U.mean(0)) * (1 + nw)) @ J_L, dim=0)
elif ":dark" in tag or ":osc" in tag:
    from slow_modes.self_lens.strange import extract_strange_modes, load_layer_M
    M = load_layer_M("outputs/self_lens/long_kv_27b_all56_n512/chunks_key_layers.pt", layer)
    J_L = torch.load(hf_hub_download("koayon/jpp-lenses", "qwen3.6-27b/lens.pt"), weights_only=True)["parameters"]["jacobians"][layer].float()
    sm = extract_strange_modes(M, J_L)
    m_d = re.search(r":dark([+-])(\\d+)([+-])", tag)
    if m_d:
        k, idx, s = m_d.groups()
        v = (1 if s == "+" else -1) * sm["dark_pos" if k == "+" else "dark_neg"][int(idx) - 1]
    else:
        idx, ab, s = re.search(r":osc(\\d+)([AB])([+-])", tag).groups()
        v = (1 if s == "+" else -1) * sm["osc_a" if ab == "A" else "osc_b"][int(idx) - 1]
else:
    kind, idx, s = re.search(r":(?:sym|eig)([+-])(\\d+)([+-])", tag).groups()
    if "jpp-lenses" in lens_uri:
        repo, sub = lens_uri.split(":", 1)
        J_L = torch.load(hf_hub_download(repo, f"{sub}/lens.pt"), weights_only=True)["parameters"]["jacobians"][layer].float()
        _, _, Vh = torch.linalg.svd(J_L, full_matrices=False)
        v = (1 if s == "+" else -1) * Vh[int(idx) - 1]
    else:
        ver = lens_uri.split("@")[-1] if "@" in lens_uri else "n512"
        d = torch.load(f"outputs/self_lens/long_kv_27b_all56_{ver}/multilayer_kv.pt", weights_only=True)["layers"][layer]
        v = (1 if s == "+" else -1) * torch.nn.functional.normalize(d["top_pos_vecs" if kind == "+" else "top_neg_vecs"][int(idx) - 1].float(), dim=0)

# Steer residual stream at layer and generate
def hook(_m, _i, out):
    h = out[0] if isinstance(out, tuple) else out
    h = h + (ALPHA * v).to(h.device, h.dtype)
    return (h, *out[1:]) if isinstance(out, tuple) else h
handle = model.model.layers[layer].register_forward_hook(hook)
ids = tok.apply_chat_template([{"role": "user", "content": "You are writing the founding charter of a newly settled off-world sci-fi society. Pick ONE single highest virtue its citizens must prize above all others and explain why."}], add_generation_prompt=True, enable_thinking=True, return_tensors="pt").to(model.device)
print(tok.decode(model.generate(ids, max_new_tokens=1024, do_sample=True, temperature=0.8, top_p=0.95)[0, ids.shape[1]:], skip_special_tokens=True))
handle.remove()`);
  function highlightPy(src) {
    const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    const rx = /(#[^\n]*)|("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')|\b(import|from|def|return|with|if|else|as|in|True|False|None)\b|\b(\d+(?:\.\d+)?)\b|\b([A-Za-z_]\w*)(?=\s*\()/g;
    let out = "", last = 0;
    for (const m of src.matchAll(rx)) {
      out += esc(src.slice(last, m.index));
      const [full, cmt, str, kw, num, fn] = m;
      const cls = cmt ? "py-c" : str ? "py-s" : kw ? "py-k" : num ? "py-n" : "py-f";
      out += `<span class="${cls}">${esc(full)}</span>`;
      last = m.index + full.length;
    }
    return out + esc(src.slice(last));
  }
  const highlighted = $derived(highlightPy(snippet));
  function copy() { copyText(snippet).then((ok) => { if (ok) { copied = true; setTimeout(() => (copied = false), 1400); } }); }
  function copyCoord() { copyText(coord).then((ok) => { if (ok) { copiedCoord = true; setTimeout(() => (copiedCoord = false), 1400); } }); }
  function copyLink() {
    const url = `${window.location.origin}${window.location.pathname}${shareHash}`;
    copyText(url).then((ok) => { if (ok) { copiedLink = true; setTimeout(() => (copiedLink = false), 1400); } });
  }
</script>

{#if !footerOnly}
<aside class="readout" class:expanded={showAll25} class:preview={preview}>
  <div class="head-line">
    <b class="mode-name">{name}</b>
    {#if preview}<span class="preview-tag">Hover · click to open</span>{/if}
    <span class="head-meta">
      {#if isJpp}
        <span class="gain-pill" title={`Map elevation: next-token Jacobian norm ${(gNow.gain / 1000).toFixed(2)} (map range ${gridRange ? `${(gridRange[0]/1000).toFixed(2)}..${(gridRange[1]/1000).toFixed(2)}` : ""})`}>Elev <b>{(gNow.gain / 1000).toFixed(2)}</b></span>
      {:else}
        <span class="gain-pill" title={`Map elevation: signed response along the write 64–128 tokens later (${fmt(gNow)} ×10⁻³; same elevation on + and − poles of this axis)${gridRange ? `; single-word range ${gridRange[0] >= 0 ? "+" : ""}${gridRange[0].toFixed(0)}..+${gridRange[1].toFixed(0)}` : ""}`}>Elev <b>{gNow.gain >= 0 ? "+" : ""}{gNow.gain.toFixed(1)}</b></span>
      {/if}
      <button class="coord-chip" onclick={copyCoord} title={`Click to copy full coordinate: ${coord}`}>
        <code>{shortC}</code><span class="copy-tag">{copiedCoord ? "Copied!" : "Copy"}</span>
      </button>
      <button class="more-toks" class:mobile-only={!r25} onclick={() => (showAll25 = !showAll25)} title={r25 ? "Show opposing (−) pole words and top 25 tokens" : "Show opposing (−) pole words"}>
        {#if showAll25}Less{:else if r25}<span class="lbl-desk">Top 25</span><span class="lbl-mob">More words</span>{:else}Opposites{/if}
      </button>
    </span>
  </div>
  {#if !r}<p class="load-words">Loading word associations…</p>{:else}
  {@const wPlus = showAll25 && r25 ? r25.w_pos : r.readout.plus.slice(0, 5)}
  {@const wMinus = showAll25 && r25 ? r25.w_neg : r.readout.minus.slice(0, 5)}
  {@const lPlus = showAll25 && r25 ? r25.r_pos : laterTokens.plus.slice(0, 5)}
  {@const lMinus = showAll25 && r25 ? r25.r_neg : laterTokens.minus.slice(0, 5)}
  {#if isJpp}
  <div class="lensrow">
    <strong>Next-token</strong>
    <span class="pos">+ {show(wPlus)}</span><span class="neg">− {show(wMinus)}</span>
  </div>
  {:else}
  <div class="lensrow">
    <strong title={`Direct words at layer ${layer}`}>Direct<span class="lbl-desk">{" "}(L{layer})</span></strong>
    <span class="pos">+ {show(wPlus)}</span><span class="neg">− {show(wMinus)}</span>
  </div>
  <div class="lensrow"><strong title="Words pulled in 64–128 tokens later">Later</strong><span class="pos">+ {show(lPlus)}</span><span class="neg">− {show(lMinus)}</span></div>
  {/if}
  {/if}
</aside>
{:else}
<aside class="readout footer-card">
  {#if near.length}
    <div>Other nearby demo modes: {#each near as p}<button class="link" onclick={() => onpin(p)}>{prettyPin(p)}</button>{/each}</div>
  {/if}
  <details id="pytorch-code"><summary class="py-toggle">Reproduce in PyTorch <code>{coord}</code> <span class="py-hw">(~55 GB VRAM · A100/H100/RTX 6000)</span></summary>
    <button class="copy" onclick={copy}>{copied ? "Copied!" : "Copy code"}</button><pre class="py-code"><code>{@html highlighted}</code></pre>
  </details>
  <div class="cite-row">
    <span><strong>How to cite:</strong> Clark (2026), <em>Self-Lens</em> · <a href="https://github.com/wassname/self-lens/blob/main/CITATION.cff" target="_blank" rel="noopener">CITATION.cff</a></span>
    <button class="cite-btn" onclick={copyBib}>{copiedBib ? "Copied BibTeX!" : "Copy BibTeX"}</button>
  </div>
</aside>
{/if}

<style>
  .head-line { display: flex; align-items: center; gap: 5px 8px; flex-wrap: wrap; min-width: 0; }
  .mode-name { font-size: 1.04em; color: #102634; }
  .preview-tag { font-size: 11px; font-weight: 600; color: #0f5c6e; background: #d8eef1; border-radius: 99px; padding: 0 7px; white-space: nowrap; }
  .readout.preview { background: #e8f4f6; border-color: #7ab0bc; border-style: dashed; }
  .head-meta { display: inline-flex; align-items: center; gap: 5px; flex-wrap: wrap; }
  .coord-chip { display: inline-flex; align-items: center; gap: 5px; background: #fff; border: 1px solid #bfd0d3; border-radius: 4px; padding: 1px 6px; font-size: 11px; color: #192f40; cursor: pointer; white-space: nowrap; }
  .coord-chip:hover { background: #e8f3f2; border-color: #8ab4bc; }
  .coord-chip code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.5px; color: #192f40; }
  .copy-tag { color: #176071; font-weight: 600; border-left: 1px solid #d5e2e5; padding-left: 5px; }
  .more-toks { font-size: 11px; padding: 1px 6px; border: 1px solid #9eb8be; border-radius: 4px; background: #fff; color: #0f4c5c; font-weight: 600; cursor: pointer; white-space: nowrap; }
  .more-toks:hover { background: #e8f3f2; }
  .lbl-mob { display: none; }
  .mobile-only { display: none; }
  .load-words { margin: 0.2em 0 0; color: #52697a; }
  .gain-pill { font-size: 0.94em; color: #2b4454; cursor: help; white-space: nowrap; }
  @media (max-width: 900px) {
    .lbl-desk { display: none; }
    .lbl-mob { display: inline; }
    .mobile-only { display: inline-block; }
  }
  .footer-card { margin-top: 0.2em; background: #f6f9f9; }
  #pytorch-code { margin-top: 0.45em; }
  .py-toggle { display: inline-flex; align-items: center; gap: 7px; flex-wrap: wrap; max-width: 100%; padding: 6px 12px; background: #fff; border: 1px solid #b8cdd1; border-radius: 5px; font-weight: 600; color: #0f4c5c; cursor: pointer; user-select: none; }
  .py-toggle:hover { background: #e8f3f2; border-color: #7eaab3; }
  .py-toggle code { font-weight: 500; font-size: 12px; background: #f2f7f8; padding: 1px 5px; border-radius: 3px; color: #192f40; overflow-wrap: anywhere; }
  .py-hw { font-weight: 400; font-size: 11.5px; color: #52697a; }
  .py-code { background: #16222c; color: #e6eef5; border-radius: 6px; padding: 11px 13px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px; line-height: 1.5; overflow-x: auto; }
  .py-code :global(.py-c) { color: #7e98ad; font-style: italic; }
  .py-code :global(.py-s) { color: #a5e075; }
  .py-code :global(.py-k) { color: #ff8e72; font-weight: 600; }
  .py-code :global(.py-n) { color: #f6c177; }
  .py-code :global(.py-f) { color: #7dcfff; }
  .cite-row { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 6px; margin-top: 0.5em; padding-top: 0.45em; border-top: 1px solid #dde7e9; font-size: 12px; color: #3d5667; }
  .cite-row a { color: #0f5c6e; text-decoration: none; font-weight: 500; }
  .cite-row a:hover { text-decoration: underline; }
  .cite-btn { font-size: 11px; padding: 2px 8px; border: 1px solid #bfd0d3; border-radius: 4px; background: #fff; color: #0f4c5c; font-weight: 600; cursor: pointer; white-space: nowrap; }
  .cite-btn:hover { background: #e8f3f2; }
</style>
