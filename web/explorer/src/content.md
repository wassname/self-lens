<!-- Plain-English About popover for Lens Explorer (Self-Lens). -->

**Code & math appendix:** [github.com/wassname/self-lens](https://github.com/wassname/self-lens) · **Weights (Hugging Face):** [wassname/self-lens-qwen3.6-27b](https://huggingface.co/wassname/self-lens-qwen3.6-27b)

### What this map shows

Every point on this map is an internal steering direction inside **Qwen3.6-27B** (a 64-layer thinking model). Adding that direction to the model's activations shifts both its private thinking trace and its final reply.

- **Self-Lens (long-horizon)** measures how a nudge at one layer changes the model's internal state 64 to 128 tokens later. **Elevation** is the signed response along the nudge: high green-to-tan regions reinforce themselves over long traces, while blue basins reverse themselves.
- **J++ Lens (next-token baseline)** measures only how a nudge changes the very next token (from `koayon/jpp-lenses`), shown for direct comparison alongside future lenses (`J-Lens`, `R-Lens`, and others).

### Reading the map and islands

- **Continent & outer islands:** Everyday words and alignment concepts form the central continent. Non-vocabulary modes sit on outer islands: **Attractors (Hub & Answer Sinks)** (asymmetric convergence directions where many early pushes pull), **Infinite & Think modes** (Wait-State loops and thinking-horizon controllers), **Delayed-onset** and **Delayed-reversing** modes (weak next-token effect, strong delayed pull), and **Rotational** planes.
- **Control modes (`Show: Control`):** Includes **Balanced Hankel** modes (jointly easy to trigger and long-lasting; our highest clean steering yield), **Boomerang** modes (early and late responses point opposite), **Rigid habits**, and the 4-octave **DC integrator** (`DC integrator 1`, reading out `"Actually"`).
- **Hover, snap & zoom:** Move the pointer over the map to preview any dot directly in the readout bar; click to lock and open its steered chat. As you zoom into a cluster, region callouts become subtle background map labels so you keep your bearings; past 4x zoom (or via search) you can inspect any individual word.
- **Highlights:** Words underlined in teal (`+`) or dotted red (`−`) inside the thinking trace and answer match the top 25 words linked to the selected direction.

### Calibration & talking to a mode locally

Each direction gets its own strength: we locate where thinking replies start to loop on a thinking-enabled probe, step back by one third, and hold that direction through both thinking and the reply (using the same seed as the default reply).

Click **Talk to it in PyTorch / vLLM** at the bottom of any direction for copyable **PyTorch (4-bit ~18 GB)** and **vLLM (`vllm-lens`)** scripts that download that exact direction from Hugging Face.

### How to cite

Michael J. Clark (2026), *Self-Lens: Long-Lag Jacobian Lenses for Mapping Self-Steering Modes in Reasoning Models*. See [CITATION.cff](https://github.com/wassname/self-lens/blob/main/CITATION.cff) or use **Copy BibTeX** at the bottom of the page.
