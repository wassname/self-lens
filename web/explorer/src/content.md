<!-- Plain-English About popover for the Lens Explorer. -->

### What this map shows

Every point on this map is an internal steering vector inside **Qwen3.6-27B** (a 64-layer thinking model). Adding a vector to the model's internal numbers shifts both its private thinking trace and its final reply.

- **Self-Lens (long-horizon)** measures how a vector added at one layer affects the model's internal state 64 to 128 tokens later. High terrain marks vectors whose effect persists or grows across long thinking traces. Underwater blue trenches (visible on layer 16 and in the dark anti-mode islands) mark vectors whose effect cancels out.
- **J++ Lens (next-token baseline)** measures only how a vector changes the very next token (a Jacobian lens from `koayon/jpp-lenses`), shown for direct comparison alongside future lenses (J-Lens, R-Lens, and others).

### Reading the map

- **Position:** Nearby points correspond to similar word vectors (2D UMAP projection of unit vectors). Zoom in to see finer landmarks and individual words.
- **Dots:** Large dots mark broad discovered modes (global styles and hidden strange modes). Small dots mark individual words and curated concepts (such as the **Alignment & Morality** region on the east side). Click any dot to read its steered reply.
- **Highlights:** Words underlined in teal (`+`) or dotted red (`−`) inside the thinking trace and answer match the top 25 words associated with the selected direction.

### How replies are generated

Each direction gets its own calibrated strength: we measure the strength where the model starts repeating itself on a thinking prompt, step back by one third, and apply that strength through both the thinking trace and the reply (using the same random seed as the default reply below).

Click **Reproduce in PyTorch** at the bottom of any direction to copy a standalone script using that point's unique coordinate (`hf:...`).
