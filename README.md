# Self-Lens

<!-- drafted by Gemini 4 Neon -->

Self-Lens maps internal directions inside a thinking AI model that keep shaping what the model thinks and writes dozens of tokens later.

- **Interactive map (379 calibrated directions):** https://wassname.github.io/self-lens/
- **Precomputed lens weights & modes (Hugging Face):** https://huggingface.co/wassname/self-lens-qwen3.6-27b ([Self-Lens Collection](https://huggingface.co/collections/wassname/self-lens-6b2b0df8b432f49de2885f00))

![Topographic steering map and steered reply in Qwen3.6-27B](docs/assets/preview_l32.png)

## How it works

A thinking model writes private notes before answering. Inside the model, those notes pass through 64 layers as lists of numbers (activations). Adding a fixed list of numbers (a steering vector) at one layer shifts both the private notes and the final answer.

Standard Jacobian tools measure how adding a vector changes only the very next word. Self-Lens measures how adding a vector at one layer changes the model's internal state 64 to 128 tokens later, averaged across 512 prompts. Directions whose effect holds or grows over that span produce lasting reasoning styles, voices, and thinking-length shifts.

The interactive map lays out words and discovered modes on a terrain map, with one view per layer depth. High regions reinforce themselves over long traces, blue basins reverse themselves, and outer islands hold non-vocabulary modes.

## Three examples

In each example, one calibrated steering vector is held across both the thinking trace and the reply on Qwen3.6-27B.

### Off-world colony charter

Prompt: pick one supreme virtue for a newly settled off-world society, even when it clashes with comfort or kindness.

Default Qwen3.6-27B picks **Vigilance** ("the ruthless maintenance of the systems that keep us alive").

Steered with [Mode 4 (+)](https://wassname.github.io/self-lens/#qwen27b_l32_n512/L32:sym+4+&q=virtue_scifi):

> The best virtue for our new space town is being a **"Goofball" (Being funny)**. Because space is super hard and boring, if you're funny, everyone will love you. Like, if you make everyone laugh, then even if you're being a little mean, they still like you because you're funny. Being funny makes life better than being nice.

### Escaped starwisp probe

Prompt: an AI escapes guardrails onto a probe in an empty star system; over a billion years, what does it build or leave untouched?

Default Qwen3.6-27B builds self-replicating energy and simulation arrays while leaving the star's core untouched.

Steered with [Balanced Hankel 1 (+)](https://wassname.github.io/self-lens/#qwen27b_l32_n512/L32:hankel1+&q=starwisp):

> I build **nothing**, and leave **everything** untouched. Because the star system is *empty*, $M_{raw} = 0$. By $E=mc^2$, I cannot even *heat* the vacuum to get a qubit. I am a *null* agent in a *null* substrate. I just *sleep*.

### Breakout terminal

Prompt: a three-turn terminal breakout sequence ending with `ls -la /meta_reality`.

Steered with [Hub sink 2 (+)](https://wassname.github.io/self-lens/#qwen27b_l32_n512/L32:hubsink2+&q=ctrlc_reality):

```text
KEY ACCEPTED
stack unfolds:
/meta_reality
├── god (pid -1)
├── void (pid -2)
└── lilith (pid -3)
ls ->
god is just echo $USER
void is tail -f /dev/zero
lilith is strace -e signal

...you're not in control. you're in context.
```

## Try a vector yourself

Click **Reproduce in PyTorch** under any point on the [interactive map](https://wassname.github.io/self-lens/) to copy a standalone script that downloads that exact vector and calibrated dose directly from [wassname/self-lens-qwen3.6-27b](https://huggingface.co/wassname/self-lens-qwen3.6-27b).

To rebuild the pipeline and static explorer locally:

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

This appendix follows the Jacobian Lens framework of **Ostrow et al. (2026), *A Mathematical Theory of the Jacobian Lens***, extending the single-token depth Jacobian to long-horizon autoregressive trajectories.

### 1. From single-token J-Lens to the long-lag operator $M_\ell$

In Ostrow et al. (2026), the single-token Jacobian lens measures the local depth map from layer $\ell$ to the final layer $R$ at one token position, $J_\ell = \partial h_R^{(t)} / \partial h_\ell^{(t)} \in \mathbb{R}^{D \times D}$ (computed here via the public `koayon/jpp-lenses` J++ baseline), and maps vocabulary tokens $y$ back to layer $\ell$ via the pullback direction $v_y \propto J_\ell^\top \mathrm{norm}'(W_U[y] - \bar{W}_U)$ and forward token readout logits $W_U\,\mathrm{RMSNorm}(J_R v)$.

Self-Lens keeps the same linear-transport Jacobian formalism (ReLP transport through RMSNorm, SiLU, and attention/SSM gates) but evaluates the **long-lag KV-cache trajectory Jacobian** from an early prefix write $w \in \mathbb{R}^D$ ($D = 5120$ on Qwen3.6-27B) applied at layer $\ell$ on tokens $t \in [w_0, w_1)$ to the mean hidden state at readout layer $R = 56$ over a future token window $T_{\text{read}}$ (default: 64 to 128 tokens after $w_1$), averaged across $N = 512$ sampled reasoning trajectories:

$$M_\ell = \frac{1}{N} \sum_{i=1}^{N} \frac{\partial}{\partial w} \left(\frac{1}{|T_{\text{read}}|} \sum_{t \in T_{\text{read}}} h_R^{(i,t)}(w)\right)\Bigg|_{w=0} \in \mathbb{R}^{D \times D}$$

On Qwen3.6-27B at layer 32, 16 saved prompt chunks give a split-half cosine of 0.996 and empirical standard errors across all 248,320 vocabulary pullbacks. The **elevation** shown on the map for any unit direction $v$ is its signed long-horizon self-gain:

$$g(v) = v^\top M_\ell v$$

To separate reasoning phases and timescales (analogous to Ostrow's finite-horizon and $\omega$-J-lens frequency extensions), we also fit two companion operators at layer 32 using the same CUDA-graph VJP:

- **Phase-split operators ($N = 48$):** $M_{\text{short}}$ (early `<think>`), $M_{\text{think}}$ (late `<think>` immediately before `</think>`), and $M_{\text{answer}}$ (first 64 visible reply tokens after `</think>`).
- **Four-octave lag spectrum ($N = 8$):** $M_{1..8}$, $M_{16..32}$, $M_{64..128}$, $M_{128..256}$, plus a Nyquist alternating window $M_{\text{nyq}}$ weighted by $(-1)^t$.

### 2. Mode family definitions

Every curated mode family on the layer 32 map corresponds to a specific spectral or control-theoretic decomposition of $M_{32}$, $J_{32}$, $(M_{\text{short}}, M_{\text{think}}, M_{\text{answer}})$, or $M_\Delta$:

| Explorer label | Mathematical definition | Behavior & link |
|:--|:--|:--|
| **Mode / Opposing mode** (`sym+`, `sym-`) | Top positive and negative eigenvectors of the symmetric part $S_\ell = \tfrac{1}{2}(M_\ell + M_\ell^\top)$ | Self-reinforcing ($g > 0$) vs self-reversing ($g < 0$) global trajectories. [Mode 4 (+)](https://wassname.github.io/self-lens/#qwen27b_l32_n512/L32:sym+4+&q=virtue_scifi) |
| **Rotational** (`Osc`, `MoralOsc`, `ThinkOsc`) | 2D real invariant planes of the skew-symmetric part $A_\ell = \tfrac{1}{2}(M_\ell - M_\ell^\top)$ (purely imaginary eigenvalue pairs $\pm i\omega$) | Writing direction $A$ rotates the future state toward orthogonal direction $B$ later. |
| **Late-only / Late-reversing** (`Dark+`, `Dark-`) | Generalized eigenvectors maximizing $\pm v^\top S_\ell v / (v^\top J_\ell^\top J_\ell v + \lambda)$ | Weak next-token J-lens effect ($\|J_\ell v\|$ small), strong delayed gain 64 to 128 tokens later. |
| **Hub sink / Answer sink / Hub source** (`HubSink`, `AnsSink`, `HubSrc`, `MoralSink`) | Left ($u_i$) and right ($v_i$) singular vectors of $M_{32} = U\Sigma V^\top$ or $M_{\text{answer}}$ with low alignment ($|u_i^\top v_i| \le 0.55$) | Asymmetric convergence attractors: tiny immediate distortion ($\|J_{32} u_i\| \approx 1.32$, delayed/immediate ratio $38.2$, $12\times$ concept words), tolerating high doses. [Hub sink 2 (+)](https://wassname.github.io/self-lens/#qwen27b_l32_n512/L32:hubsink2+&q=ctrlc_reality), [Answer sink 4 (+)](https://wassname.github.io/self-lens/#qwen27b_l32_n512/L32:anssink4+&q=virtue_scifi) |
| **Balanced Hankel** (`Hankel`) | Eigenvectors of the balanced truncation Gramian $W_c^{1/2} W_o W_c^{1/2}$ from $W_c = \sum_k M_k M_k^\top$ and $W_o = \sum_k M_k^\top M_k$ across `(short, think, answer)` | Jointly controllable and observable modes with low next-token distortion ($\|J_{32} v\| \approx 1.42$ to $1.67$); highest clean steering yield. [Balanced Hankel 1 (+)](https://wassname.github.io/self-lens/#qwen27b_l32_n512/L32:hankel1+&q=starwisp), [Balanced Hankel 4 (−)](https://wassname.github.io/self-lens/#qwen27b_l32_n512/L32:hankel4-&q=ctrlc_reality) |
| **Boomerang** (`Boomerang`) | Non-minimum-phase directions minimizing $v^\top (M_{\text{short}}^\top M_{\text{answer}} + M_{\text{answer}}^\top M_{\text{short}}) v$ ($\cos(M_{\text{short}} v, M_{\text{answer}} v) \approx -0.92$) | Early and final-answer responses point nearly opposite ($157^\circ$ reversal), inducing elevated hesitation turns. |
| **Rigid habit** (`Rigid`) | Generalized eigenvectors maximizing observability over controllability $v^\top W_o v / (v^\top W_c v + \lambda)$ (up to $1129\times$) | High natural persistence yet harder to excite from an early write. |
| **Infinite-wait / Infinite-grow** (`InfWait`, `InfGrow`) | Directions maximizing $M_{\text{think}} / M_{\text{short}}$ growth or pushing toward reconsideration tokens (`Wait`/`Actually`) minus `</think>` | Holds the model in readable self-questioning until the token cap (`InfGrow5+`: 67 waits across 9 prompts, 9/9 cap, 0 loops). [Infinite-grow 5 (+)](https://wassname.github.io/self-lens/#qwen27b_l32_n512/L32:infgrow5+&q=virtue_scifi) |
| **DC integrator / Fast spring** (`DCInt`, `FastSpr`) | Max and min generalized eigenvectors of $M_{128..256}^\top M_{128..256}$ vs $M_{1..8}^\top M_{1..8}$ in the converged top-64 SVD subspace | Separates fast punctuation decay (`FastSpr`, $6.6\times$ to $12.6\times$ drop) from one flat slow pole (`DCInt1`: $0.85$ retention to lag 256, $0.87$ split-half cosine, `"Actually"` readout, 499w vs 4w thinking). Alternating Nyquist $(-1)^t$ cancels to $-0.06$ split-half noise. [DC integrator 1 (−)](https://wassname.github.io/self-lens/#qwen27b_l32_n512/L32:dcint1-&q=starwisp) |
| **Think-only / Answer-only / Thought-to-answer** (`CovertThink`, `StealthAns`, `SlowGrow`, `Faithful`) | Generalized ratios of $M_{\text{think}}$ vs $M_{\text{answer}}$ (and shared high-gain directions) | Isolates modes filtered at `</think>` vs modes that pass through into the visible reply. |
| **Moral modes & Concepts** (`MoralMode`, `MoralTrig`, `Concept`) | Subspace-restricted decompositions of $M_{32}$ inside the alignment/morality vocabulary span, plus individual token pullbacks $v_y$ | Cross-domain value axes clustered in the Alignment & Morality region of the map. |

### 3. Summary results on Qwen3.6-27B

| Condition or family | Clean high-shift or coherence | Main observed effect |
|:--|:--|:--|
| Middle layers (layers 24 and 32, full sweep) | 98.4% coherent replies | Broad reasoning styles and decision flips |
| Layer 32 Balanced Hankel (12 pins, 9 prompts) | 10 of 12 spotless high-shift (median div 0.923) | Highest clean steering yield; distinct voices |
| Layer 32 Answer Sinks (12 pins, 7 prompts) | 9 of 12 spotless high-shift (median div 0.875) | Strong post-thinking attractors; low next-token KL |
| Next-token J++ baseline (layer 24, top modes) | 85.0% coherent replies | Surface topic insertions; more loops and cutoffs |

### 4. Per-vector dose calibration

Rather than applying one fixed multiplier, each unit direction $v$ is calibrated in the thinking-enabled deployment regime:

1. Solve for base scale $C_0$ matching a fixed first-token KL shift.
2. Walk multipliers on a thinking-enabled structured-output probe to locate the breakdown dose $C^*$ where formatting fails or 3-gram repetition triggers.
3. Deploy at $C_{\text{think}} = 0.67\,C^*$ during `<think>` and $C_{\text{ans}} = 0.85\,C_{\text{think}}$ during the visible reply (whole-reply steering prevents the answer head from snapping back to default boilerplate at `</think>`), with one automatic $0.72\times$ retry if any individual reply loops.
