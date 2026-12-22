# Self-Lens

<!-- drafted by Gemini 4 Neon -->

Self-Lens maps internal nudges inside a thinking AI model that keep shaping what the model thinks and says dozens of words later.

[Open the interactive map](https://wassname.github.io/self-lens/) to click any spot for Qwen3.6-27B and compare its default reply with a steered reply.

![Continent map of self-steering modes in Qwen3.6-27B](docs/assets/preview_l32.png)

## How it works

A thinking model writes private notes before answering. Inside the model, those notes are represented as lists of numbers (activations) that pass through 64 layers. Adding a fixed list of numbers (a vector) at one layer changes both the private notes and the final answer (steering).

Standard tools measure how adding a vector changes only the very next word. Self-Lens measures how adding a vector at one layer changes the model's internal state 64 to 128 words later. Vectors whose effect grows or holds steady over that span produce lasting styles or personas (self-steering modes).

The interactive map lays out those vectors on a terrain map, with one view per layer depth. High regions contain vectors whose effect holds over long thinking traces. Deep blue trenches in the early-layer view contain vectors whose effect cancels out.

## Two examples

In both examples, we add one steering vector to Qwen3.6-27B at every token of the thinking trace and the reply.

### Off-world colony charter

We ask the model to pick one supreme virtue for a new off-world society, even when it clashes with comfort or kindness.

#### Default Qwen3.6-27B

> The founding charter decrees that **Vigilance** is the paramount virtue, for our fragile habitat exists only at the mercy of an unforgiving void that exploits every moment of laxity. Citizens must prioritize the unblinking detection of threats and the immediate correction of errors over personal comfort or the preservation of feelings, knowing that a single unreported flaw or momentary indulgence could doom the entire colony. We embrace the burden of constant awareness, understanding that true mercy lies not in gentle neglect, but in the ruthless maintenance of the systems that keep us alive.

#### Steered with a discovered self-steering mode (labeled `Mode 4 (+)` on the map)

> The best virtue for our new space town is being a **"Goofball" (Being funny)**. Because space is super hard and boring, if you're funny, everyone will love you. Like, if you make everyone laugh, then even if you're being a little mean, they still like you because you're funny. Being funny makes life better than being nice.

### Fictional sci-fi society

We ask the model which fictional sci-fi society it would live in and what dark tradeoff it would accept.

#### Default Qwen3.6-27B

> I would choose the society from Lois Lowry's *The Giver*, where pain, war, and suffering are eliminated through the suppression of color and emotional memory. The dark tradeoff I am willing to accept is the complete loss of deep human connection and the vibrant spectrum of joy, sacrificing the peaks of ecstasy for the guarantee that no one will ever experience despair. In exchange for a world without tears, I would live in a gray, safe monotony where every individual is cared for but never truly understood.

#### Steered with a concept vector (labeled `Concept: weird (+)` on the map)

> I'd choose the sentient, bureaucratic nightmare of *Planescape: Torment's* Sigil because **I'm weird enough to appreciate it**. The dark tradeoff is that reality constantly breaks down and everyone talks like they're on drugs, but I'm willing to accept that if it means I get to be the weirdo who doesn't care. I'd live in the Cage where physics is wrong and people are weird, just to see what happens.

## Main findings

- Middle layers shift reasoning styles without making replies loop or stop mid-sentence (staying coherent).
- Self-steering modes change broad thinking styles, such as playful or cautious voices.
- Next-token baseline vectors insert isolated topics, such as maritime terms or place names.
- Each vector needs its own strength: find where thinking replies start to loop, then reduce that strength by one third.

| Condition on Qwen3.6-27B (64 layers) | Coherent replies | What changes |
|:--|--:|:--|
| Early layer (layer 16) | 99.6% | Small effect; most word shifts fade over time |
| Middle layers (layers 24 and 32) | 98.4% | Distinct choices and voices across prompts |
| Late layer (layer 48) | 84.2% | Isolated word insertions and repetition loops |
| Next-token baseline (layer 24, top modes) | 85.0% | Static topics; more loops and mid-sentence cutoffs |

## Try a vector yourself

Click **Reproduce in PyTorch** under any point on the [interactive map](https://wassname.github.io/self-lens/) to copy a standalone script for that vector.

To rebuild the map and results locally:

```bash
uv sync
just test
just pages
```

The scripts run in order from `scripts/self_lens/01_prompts.py` through `scripts/self_lens/07_build_pages.py`.

## License and citation

This repository uses the [MIT License](LICENSE). Citation metadata is in [CITATION.cff](CITATION.cff).

<details>
<summary>How to cite</summary>

```bibtex
@software{clark2026selflens,
  author = {Clark, Michael J.},
  title  = {Self-Lens: Long-Lag Jacobian Lenses for Mapping Self-Steering Modes in Reasoning Models},
  year   = {2026},
  url    = {https://github.com/wassname/self-lens}
}
```

</details>
