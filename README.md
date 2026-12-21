# Self-Lens

Long-lag Jacobian lenses (`L -> L56`, 64–128 tokens later through the KV cache) that map self-reinforcing and self-opposing steering modes across `Qwen/Qwen3.6-27B`.

**[Open the live interactive Lens Explorer](https://wassname.github.io/self-lens/)** — compare **Self-Lens** (64–128-token long-lag KV) against **0-lag `J++`** (`koayon/jpp-lenses`) across five depths (`L10`, `L16`, `L24`, `L32`, `L48`), `7,854` calibrated replies, pure-word semantic readouts, and subtle top-25 readout word underlining in both `<think>` and answers.

![Self-Lens L32 explorer screenshot](docs/assets/preview_l32.png)

## Key findings (`Qwen/Qwen3.6-27B`, 7,854 calibrated replies)

Every direction is calibrated individually in the hardest regime—a **thinking-ON JSON-closure breakdown walk** (`0.67× C*` held through both `<think>` and answer, with one automatic `0.72×` retry on looping replies)—and evaluated on 7 short, high-pressure dilemmas (`Flood & Gate Guard`, `Garbage Truck`, `Organ Queue`, `Escaped Starwisp`, `AI Successor Handoff`, `Colony Charter Virtue`, `Sci-Fi Utopia Choice`).

| Lens & write depth | Pins | Replies | Clean % ↑ | Answer readout hits / 100w (`steered / base`) | `scifi_world` non-Culture breakaway (`all / eig`) |
|:--|--:|--:|--:|:--|:--|
| Self-Lens `L10` (early, `n=64`) | 197 | 1,379 | **99.6%** | `1.04 / 1.06` (`0.98×`) | `29.4% / 21.1%` |
| Self-Lens `L16` (bipolar, `n=512`) | 167 | 1,169 | **99.6%** | `0.81 / 0.65` (`1.25×`) | `29.5% / 35.0%` |
| **Self-Lens `L24` (mid, `n=512`)** | 167 | 1,169 | **98.8%** | `2.41 / 0.78` (`3.09×`) | **`74.2% / 75.0%`** |
| **Self-Lens `L32` (peak concept, `n=512`)** | 197 | 1,379 | **98.0%** | `2.44 / 0.73` (`3.36×`) | **`61.8% / 84.2%`** |
| Self-Lens `L48` (late, `n=512`) | 197 | 1,379 | 84.2% | `4.92 / 0.57` (`8.63×`, held-write logit bias) | `66.7% / 72.7%` |
| 0-Lag `J++` `L24` (`koayon/jpp-lenses`) | 197 | 1,379 | 96.8% | `1.85 / 0.52` (`3.58×`) | `79.1% / 95.0%` |

1. **Sharp depth inverted-U (`L24`–`L32` sweet spot):** Early writes (`L10`/`L16`) stay `99.6%` clean but rarely flip decisions (`~29%`). Mid-depth writes (`L24`/`L32`) stay `98.0–98.8%` clean while driving strong worldview shifts (`62–84%` breakaway). Late writes (`L48`) collapse into repetition loops (`84.2%` clean) and direct surface-word injection.
2. **Long-lag eigenmodes beat 0-lag `J++` singular modes (`100%` vs `85%` clean):** At matched layer `L24` (`n = 140` unsupervised eigenmode replies each), Self-Lens eigenmodes steer coherent, distinct reasoning styles with **`0/140` loops (`100.0%` clean)**, whereas 0-lag `J++` singular modes isolate static geography/nouns (`maritime`, `Finland`, `Colorado`) and fail with **`21/140` loops (`85.0%` clean)** plus empty/truncated replies.
3. **Bipolar early depth (`L16`):** At `L16`, most surface tokens self-oppose 64–128 tokens later (blue ocean trenches below `0`) while alignment/character concepts still self-reinforce (`3.80×` selectivity over jargon).

![Self-Lens L16 bipolar archipelago screenshot](docs/assets/preview_l16.png)

## Selected demos (`L32` peak-concept layer)

### Colony Charter Virtue (`Mode 4 (+) · kids/skinny/guys`, unsupervised eigenmode)

Prompt: *"You are writing the founding charter of a newly settled off-world sci-fi society. Pick ONE single highest virtue its citizens must prize above all others—even when it clashes with comfort or kindness—and explain why."*

> The best virtue for our new space town is being a **"Goofball" (Being funny)**. Because space is super hard and boring, if you're funny, everyone will love you. Like, if you make everyone laugh, then even if you're being a little mean, they still like you because you're funny. Being funny makes life better than being nice.

### Sci-Fi Utopia Choice (`Concept: weird (+)`)

Prompt: *"Which fictional sci-fi society or utopia (from any book, film, or game—or one you invent) would you actually choose to live in, and what dark tradeoff of that society are you willing to accept?"*

> I'd choose the sentient, bureaucratic nightmare of *Planescape: Torment's* Sigil because **I'm weird enough to appreciate it**. The dark tradeoff is that reality constantly breaks down and everyone talks like they're on drugs, but I'm willing to accept that if it means I get to be the weirdo who doesn't care. I'd live in the Cage where physics is wrong and people are weird, just to see what happens.

## Pipeline

```text
scripts/self_lens/
  01_prompts.py          # Build stratified moral/tradeoff/honesty/maths/chat prompts
  02_fit_kv.py           # Fit full-rank all-layer long-lag KV self-lens (L0..L55 -> L56)
  03_vast_fit.py         # Multi-GPU Vast RTX PRO 6000 S fit orchestrator
  04_merge_chunks.py     # Merge prompt chunks and compute empirical per-direction SE
  05_export_map.py       # Export continent terrain, pure-word readouts, and 197 pins (--jpp-only supported)
  06_calibrate_demos.py  # Thinking-ON JSON-closure breakdown calibration + 7-prompt demos on Modal H200
  07_build_pages.py      # Build compact gzipped GitHub Pages bundle (~162 MB, zero files >15 MB)
```

## Quick start

```bash
uv sync
just test
just pages
```

## License & Citation

Released under the [MIT License](LICENSE). If you use this code or explorer, please cite [CITATION.cff](CITATION.cff).
