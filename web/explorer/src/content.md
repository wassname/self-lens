<!-- Plain-English About popover for the Self-Lens Explorer. -->

**Code, notebooks & data pipeline:** [github.com/wassname/self-lens](https://github.com/wassname/self-lens)

### What this map shows

Every point on this map is an internal steering vector inside **Qwen3.6-27B** (a 64-layer thinking model). Adding a vector to the model's internal state shifts both its private thinking trace and its final reply.

- **Self-Lens (long-horizon)** measures the signed response along a vector 64 to 128 tokens after writing it at one layer. **Elevation** on the map is this signed response (in thousandths): high green-to-white hills reinforce themselves over long thinking traces, while blue underwater trenches reverse themselves.
- **J++ Lens (next-token baseline)** measures only how a vector changes the very next token (from `koayon/jpp-lenses`), shown for direct comparison alongside future lenses (`J-Lens`, `R-Lens`, and others).

### Reading the map

- **Position:** Nearby points correspond to similar word vectors (2D UMAP projection). At overview zoom, broad continent regions are auto-labeled by topic; zoom in to inspect fine landmarks and individual words.
- **Outer islands (layers 24 & 32):** **Late-only** and **Late-reversing** modes have weak next-token effect yet strong response 64 to 128 tokens later; **Rotational** modes live on skew-symmetric planes where writing direction A shifts the model toward direction B later.
- **Dots & snap:** Large dots mark broad discovered modes; small dots mark words and curated concepts (such as **Alignment & Morality**). At overview zoom, hovering or tapping snaps to the nearest demo dot; zoom in past 4x or use search to inspect any individual word.
- **Highlights:** Words underlined in teal (`+`) or dotted red (`−`) inside the thinking trace and answer match the top 25 words associated with the selected direction.

### How replies are generated

Each direction gets its own calibrated strength: we measure the strength where the model starts repeating itself on a thinking prompt, step back by one third, and apply that strength through both the thinking trace and the reply (using the same random seed as the default reply below).

Click **Reproduce in PyTorch** at the bottom of any direction to copy a standalone script using that point's unique coordinate (`hf:...`), or inspect the full source at [github.com/wassname/self-lens](https://github.com/wassname/self-lens).

### How to cite

Michael J. Clark (2026), *Self-Lens: Long-Lag Jacobian Lenses for Mapping Self-Steering Modes in Reasoning Models*. See [CITATION.cff](https://github.com/wassname/self-lens/blob/main/CITATION.cff) or use the **Copy BibTeX** button at the bottom of the page.
