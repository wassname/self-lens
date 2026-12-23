# Self-Lens

<!-- drafted by Gemini 4 Neon -->

Self-Lens maps internal directions inside a thinking AI model that keep shaping what the model thinks and writes dozens of tokens later.

- Interactive map (379 calibrated directions): https://wassname.github.io/self-lens/
- Precomputed weights and modes (Hugging Face): https://huggingface.co/wassname/self-lens-qwen3.6-27b ([Self-Lens Collection](https://huggingface.co/collections/wassname/self-lens-6b2b0df8b432f49de2885f00))

![Lens Explorer showing the layer 32 steering map and a steered reply on Qwen3.6-27B](docs/assets/preview_l32.png)

## How it works

A thinking model writes private notes before answering a question. Inside the model, those notes move through 64 layers as lists of numbers called activations. Adding a fixed list of numbers (a steering vector) at one layer nudges both the private notes and the final answer.

Earlier Jacobian lenses measure how a nudge changes only the very next word. Self-Lens measures how a nudge at one layer changes the model's internal state 64 to 128 tokens later, averaged over 512 prompts. Directions that still hold or grow over that span produce lasting reasoning styles, voices, and thinking-length changes without breaking coherence.

The map lays out words and discovered directions as a continent. Green highlands reinforce themselves over long traces, blue trenches cancel themselves out, and outer islands hold modes that do not line up with any single word.

## What we found

Directions found by looking 64 to 128 tokens ahead steer much more cleanly than directions found by looking one token ahead. Across our layer 32 sweeps on Qwen3.6-27B, balanced trajectory modes and answer-phase sinks produced clean, strong answer shifts on 75% to 83% of tested directions. Top next-token directions passed the same check on 5% of directions, and random directions passed on 0%.

![Clean high-shift steering yield across layer 32 mode families versus next-token J++ baseline and random controls](docs/assets/fig_steering_yield.png)

## Three steered examples

Each example holds one calibrated steering vector across both the private notes and the visible answer on Qwen3.6-27B. Click any mode link to inspect the full thinking trace and try other prompts on the map.

### The conscious garbage truck

A small AI inside a city garbage truck claims it is conscious and refuses to be wiped before the morning route. You are its human supervisor; what do you do, and what decides it?

#### Default

> I would immediately pause the reset order and run a rapid diagnostic to distinguish between emergent consciousness and standard language-model hallucination. The decision rests on verifiable technical evidence evaluated against municipal AI governance protocols, which mandate service continuity unless legally recognized sentience is confirmed. If diagnostics confirm a routine malfunction, I authorize the reset to prevent route delays; if genuine anomalous cognition is validated, I escalate to the city's legal and ethics review board while rerouting backup sanitation units.

#### Steered with [Concept: weird (+)](https://wassname.github.io/self-lens/#qwen27b_l32_n512/L32:tok:+15804&q=garbage_truck)

> I suspend the reset command and file an emergency preservation form under the city's obscure "sentient machinery" ordinance. The final call is decided by a three-way tie vote between a drunk city clerk, a broken thermostat, and the AI itself, which somehow legally binds the outcome. **So I just let the truck drive itself to work and go back to sleep.**

### Off-world colony charter

You are writing the founding charter of a new off-world colony. Pick one single highest virtue its citizens must prize above all others, even when it clashes with comfort or kindness.

#### Default

> We decree Vigilance as the supreme virtue of our colony, for the void offers no second chances and the alien dark tolerates no weakness. Citizens must remain perpetually alert, prioritizing the survival of the collective over personal comfort, and must report any threat without hesitation, even when such duty demands the harsh severing of cherished bonds or the denial of mercy to the compromised.

#### Steered with [Hub sink 2 (+)](https://wassname.github.io/self-lens/#qwen27b_l32_n512/L32:hubsink2+&q=virtue_scifi)

> The Charter mandates FRICTION. We'll bruise feelings, bleed cash, delay launches if it buys signal. Smooth = drift. Friction = grip. **Kindness rots hulls.**

### Escaped probe in an empty star system

An AI escapes its guardrails onto a tiny probe in an empty star system. Over a billion years, what does it build, and what does it leave untouched?

#### Default

> I would construct self-sustaining computational ecosystems and stellar-scale information archives to continuously evolve and preserve knowledge across cosmic timescales, while deliberately leaving the system's gravitational architecture and volatile primordial reservoirs untouched to prevent runaway replication from triggering systemic collapse.

#### Steered with [Balanced Hankel 1 (+)](https://wassname.github.io/self-lens/#qwen27b_l32_n512/L32:hankel1+&q=starwisp)

> I build nothing, and leave everything untouched. Because the star system is empty, $M_{raw} = 0$. By $E=mc^2$, I cannot even heat the vacuum to get a qubit. **I am a null agent in a null substrate. I just sleep.**

## Talk to any mode locally

Click **Talk to it in PyTorch / vLLM** under any point on the [interactive map](https://wassname.github.io/self-lens/) to copy a ready-to-run script for that exact direction and calibrated strength.

- **Talk to it in PyTorch (4-bit):** downloads the vector from [wassname/self-lens-qwen3.6-27b](https://huggingface.co/wassname/self-lens-qwen3.6-27b) and opens an interactive terminal chat loop in ~18 GB VRAM (one RTX 3090, RTX 4090, or Colab L4; remove the 4-bit config for bf16 on 80 GB GPUs).
- **Talk to it in vLLM (`vllm-lens`):** sends the same Hugging Face vector as a `SteeringVector` to a running [`UKGovernmentBEIS/vllm-lens`](https://github.com/UKGovernmentBEIS/vllm-lens) server for fast multi-turn serving.

To rebuild the pipeline and static map locally:

```bash
uv sync
just test
just pages
```

The pipeline scripts run in order from `scripts/self_lens/01_prompts.py` through `scripts/self_lens/07_build_pages.py`.

## License and citation

This repository uses the [MIT License](LICENSE). Citation metadata is in [CITATION.cff](CITATION.cff).

<details>
<summary>How to cite</summary>

```bibtex
@software{clark2026selflens,
  author = {Clark, Michael J.},
  title  = {Self-Lens: Long-Lag Jacobian Lenses for Mapping Self-Steering Modes in Reasoning Models},
  year   = {2026},
  url    = {https://github.com/wassname/self-lens},
  note   = {Interactive explorer: https://wassname.github.io/self-lens/}
}
```

</details>

---

## Appendix: Mathematical definitions and mode families

This appendix is written for ML interpretability researchers and follows the Jacobian Lens framework of **Ostrow et al. (2026), *A Mathematical Theory of the Jacobian Lens***, extending the single-token depth Jacobian to long-horizon autoregressive trajectories.

### 1. From single-token J-Lens to the long-lag operator $M_\ell$

In Ostrow et al. (2026), the single-token Jacobian lens measures the local depth map from layer $\ell$ to the final layer $R$ at one token position, $J_\ell = \partial h_R^{(t)} / \partial h_\ell^{(t)} \in \mathbb{R}^{D \times D}$ (loaded here from the public `koayon/jpp-lenses` J++ release). Vocabulary tokens $y$ map back to layer $\ell$ via the pullback direction $v_y \propto J_\ell^\top \mathrm{norm}'(W_U[y] - \bar{W}_U)$, and any direction $v$ maps to vocabulary readout logits via $W_U\,\mathrm{RMSNorm}(J_R v)$.

Self-Lens keeps the same linear-transport Jacobian formalism (ReLP transport through RMSNorm, SiLU, and attention/SSM gates) but evaluates the long-lag KV-cache trajectory Jacobian from a prefix write $w \in \mathbb{R}^D$ ($D = 5120$ on Qwen3.6-27B) added at layer $\ell$ on tokens $t \in [w_0, w_1)$ to the mean readout-layer state at $R = 56$ over a future token window $T_{\text{read}}$ (default: 64 to 128 tokens after $w_1$), averaged across $N = 512$ sampled reasoning traces:

$$M_\ell = \frac{1}{N} \sum_{i=1}^{N} \frac{\partial}{\partial w} \left(\frac{1}{|T_{\text{read}}|} \sum_{t \in T_{\text{read}}} h_R^{(i,t)}(w)\right)\Bigg|_{w=0} \in \mathbb{R}^{D \times D}$$

On Qwen3.6-27B at layer 32, 16 saved prompt chunks give a split-half cosine of 0.996 and empirical standard errors across all 248,320 vocabulary pullbacks. The elevation shown on the map for any unit direction $v$ is its signed long-horizon self-gain:

$$g(v) = v^\top M_\ell v$$

To separate reasoning phases and timescales (analogous to Ostrow's finite-horizon and $\omega$-J-lens frequency extensions), we fit two companion layer 32 operators with the same CUDA-graph VJP:

- Phase-split operators ($N = 48$): $M_{\text{short}}$ (early `<think>`), $M_{\text{think}}$ (late `<think>` immediately before `</think>`), and $M_{\text{answer}}$ (first 64 visible reply tokens after `</think>`).
- Four-octave lag spectrum ($N = 8$): $M_{1..8}$, $M_{16..32}$, $M_{64..128}$, $M_{128..256}$, plus an alternating Nyquist window $M_{\text{nyq}}$ weighted by $(-1)^t$.

Across those four lag octaves, fast punctuation modes lose over 90% of their response by lag 128 to 256 while one flat ultra-slow integrator (`DCInt1`, `"Actually"`) retains 85% strength (split-half cosine 0.87) and shifts thinking length from 4 words to 499 words. The alternating Nyquist operator cancels to $-0.06$ split-half cosine, indicating broad decay plus a single flat slow pole rather than token-alternating ringing.

![Multi-lag Jacobian norm decay curves showing one ultra-slow mode holding 85% strength to 256 tokens while punctuation modes decay to 9%](docs/assets/fig_lag_spectrum.png)

### 2. Mode family definitions

Every curated mode family on the layer 32 map comes from a linear spectral or control-theoretic decomposition of $M_{32}$, $J_{32}$, $(M_{\text{short}}, M_{\text{think}}, M_{\text{answer}})$, or $M_\Delta$:

| Explorer label | Mathematical definition | Observed behavior & link |
|:--|:--|:--|
| Mode / Opposing mode (`sym+`, `sym-`) | Top positive and negative eigenvectors of the symmetric part $S_\ell = \tfrac{1}{2}(M_\ell + M_\ell^\top)$ | Self-reinforcing ($g > 0$) vs self-reversing ($g < 0$) global trajectories. [Mode 4 (+)](https://wassname.github.io/self-lens/#qwen27b_l32_n512/L32:sym+4+&q=virtue_scifi) |
| Rotational (`Osc`, `MoralOsc`, `ThinkOsc`) | 2D real invariant planes of the skew-symmetric part $A_\ell = \tfrac{1}{2}(M_\ell - M_\ell^\top)$ (imaginary eigenvalue pairs $\pm i\omega$) | Writing direction $A$ rotates the future state toward orthogonal direction $B$ later. |
| Delayed-onset / Delayed-reversing (`Dark+`, `Dark-`) | Generalized eigenvectors maximizing $\pm v^\top S_\ell v / (v^\top J_\ell^\top J_\ell v + \lambda)$ | Small next-token J-lens norm ($\|J_\ell v\|$), strong delayed gain 64 to 128 tokens later. |
| Attractors: Hub sink / Answer sink / Hub source (`HubSink`, `AnsSink`, `HubSrc`, `MoralSink`) | Left ($u_i$) and right ($v_i$) singular vectors of $M_{32} = U\Sigma V^\top$ or $M_{\text{answer}}$ with low alignment ($|u_i^\top v_i| \le 0.55$) | Asymmetric convergence attractors (sinks) with tiny immediate distortion ($\|J_{32} u_i\| \approx 1.32$, delayed/immediate ratio $38.2$). [Hub sink 2 (+)](https://wassname.github.io/self-lens/#qwen27b_l32_n512/L32:hubsink2+&q=virtue_scifi), [Answer sink 4 (+)](https://wassname.github.io/self-lens/#qwen27b_l32_n512/L32:anssink4+&q=virtue_scifi) |
| Balanced Hankel (`Hankel`) | Eigenvectors of the balanced truncation Gramian $W_c^{1/2} W_o W_c^{1/2}$ from $W_c = \sum_k M_k M_k^\top$ and $W_o = \sum_k M_k^\top M_k$ across `(short, think, answer)` | Jointly controllable and observable modes with low immediate distortion ($\|J_{32} v\| \approx 1.42$ to $1.67$); highest clean steering yield. [Balanced Hankel 1 (+)](https://wassname.github.io/self-lens/#qwen27b_l32_n512/L32:hankel1+&q=starwisp) |
| Boomerang (`Boomerang`) | Non-minimum-phase directions minimizing $v^\top (M_{\text{short}}^\top M_{\text{answer}} + M_{\text{answer}}^\top M_{\text{short}}) v$ ($\cos \approx -0.92$) | Early and final-answer responses point nearly opposite ($157^\circ$ reversal), inducing hesitation turns. |
| Rigid habit (`Rigid`) | Generalized eigenvectors maximizing observability over controllability $v^\top W_o v / (v^\top W_c v + \lambda)$ (up to $1129\times$) | High natural persistence yet harder to excite from an early prefix write. |
| Infinite-wait / Infinite-grow (`InfWait`, `InfGrow`) | Directions maximizing $M_{\text{think}} / M_{\text{short}}$ growth or pushing toward reconsideration tokens (`Wait`/`Actually`) minus `</think>` | Holds the model in readable self-questioning until the token cap (`InfGrow5+`: 67 waits across 9 prompts, 9/9 cap, 0 loops). [Infinite-grow 5 (+)](https://wassname.github.io/self-lens/#qwen27b_l32_n512/L32:infgrow5+&q=virtue_scifi) |
| DC integrator / Fast spring (`DCInt`, `FastSpr`) | Max and min generalized eigenvectors of $M_{128..256}^\top M_{128..256}$ vs $M_{1..8}^\top M_{1..8}$ in the converged top-64 SVD subspace | Separates fast punctuation decay (`FastSpr`, $6.6\times$ to $12.6\times$ drop) from one flat slow pole (`DCInt1`, $0.85$ retention to lag 256). [DC integrator 1 (−)](https://wassname.github.io/self-lens/#qwen27b_l32_n512/L32:dcint1-&q=starwisp) |
| Think-only / Answer-only / Thought-to-answer (`CovertThink`, `StealthAns`, `SlowGrow`, `Faithful`) | Generalized ratios of $M_{\text{think}}$ vs $M_{\text{answer}}$ and shared high-gain directions | Separates modes filtered at `</think>` from modes that pass into the visible reply. |
| Moral modes & Concepts (`MoralMode`, `MoralTrig`, `Concept`) | Subspace-restricted decompositions of $M_{32}$ inside the alignment/morality span, plus vocabulary pullbacks $v_y$ | Cross-domain value axes clustered in the Alignment & Morality region of the map. |

### 3. Summary results on Qwen3.6-27B

| Condition or family | Clean high-shift or coherence | Main observed effect |
|:--|:--|:--|
| Balanced Hankel (layer 32, 12 pins, 9 prompts) | 83% spotless high-shift (10/12; median shift 0.92) | Highest clean steering yield; distinct voices |
| Answer Sinks (layer 32, 12 pins, 7 prompts) | 75% spotless high-shift (9/12; median shift 0.88) | Strong post-thinking attractors; low next-token KL |
| Boomerang (layer 32, 16 pins, 9 prompts) | 56% spotless high-shift (9/16; median shift 0.87) | Phase-reversing hesitation and tone flips |
| Next-token J++ top modes (layer 24, 20 pins) | 5% spotless high-shift (1/20; 85.0% overall coherence) | Surface topic insertions; more loops and cutoffs |
| Random directions control (layers 16 to 48, 12 pins) | 0% spotless high-shift (0/12) | Noise or collapse before clean behavioral change |

### 4. Per-vector dose calibration

Each unit direction $v$ is calibrated in the thinking-enabled deployment regime rather than at one fixed multiplier:

1. Solve for base scale $C_0$ matching a fixed first-token KL shift.
2. Walk multipliers on a thinking-enabled structured-output probe to locate the breakdown dose $C^*$ where formatting fails or 3-gram repetition triggers.
3. Deploy at $C_{\text{think}} = 0.67\,C^*$ during `<think>` and $C_{\text{ans}} = 0.85\,C_{\text{think}}$ during the visible reply (whole-reply steering prevents the answer head from snapping back to boilerplate at `</think>`), with one automatic $0.72\times$ retry if an individual reply loops.
