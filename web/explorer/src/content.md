<!-- Appendix text for the explorer. Plain Markdown; {{title}}, {{n}}, {{sv1}}, {{readout}} and {{demo_note}} come from the lens's meta.json. Edit prose here only. -->

**{{title}}.** Each point is a write: one vocabulary token's unembedding row passed back through the {{readout}} readout lens, in both signs, plus the lens's named axes. {{n}} directions in all. Nothing is filtered; the byte/punctuation toggle only hides search results.

**Position** comes from UMAP of the writes themselves (cosine, after a 64-dimensional PCA), so similar words sit together. It does not show how similar the replies will be.

**Elevation** is the self-steering gain of a write: how much adding a residual vector at the write layer reinforces (or opposes) itself 64–128 tokens later in the model's thinking (read at layer 56 via the KV cache), smoothed on the map. Areas with few points are sea. Zooming in reveals finer terrain and more region labels; each label names nearby words.

**Readouts.** "100 tok later (L56)" shows the top tokens predicted 64–128 tokens after the write; "Write meaning" shows the tokens the write itself moves toward at the write layer via {{readout}}.

**Paired replies.** Dark dots mark selected directions with pre-generated replies. The left column is the unsteered model; the right column adds the direction during thinking (at a KL-matched dose) and releases it before the final answer. Click "Thinking" above any answer to inspect the chain of thought.

**Selection.** On 27B, both replies must finish without a flagged loop, role leak or missing answer and score at least 2.8/4 for coherence from Jev. Both use the same seed. We prefer answer calibration, then select the strongest tested multiple that passes. Ties favour more distinct answers where judged, then higher coherence. Hover over the strength for the seed and source. The 4B replies use different seeds and have completion checks only, not Jev ratings.

**Strength.** A multiple of the write size giving RMS KL 1 over 32 unsteered tokens, either at the answer start or at the reply opening. These are different reference sizes. A passing example does not establish a threshold for other samples.
