# jaxprobe

Interpretability tools for JAX models: capture and patch activations, train sparse autoencoders, steer,
browse features, and trace circuits. PyTorch has TransformerLens, nnsight, SAELens and circuit-tracer;
JAX has had no maintained equivalent since Penzai was archived. jaxprobe aims to fill that gap.

**Status: pre-alpha.** `core`, `sae`, `steer`, `dash`, `autointerp`, `lens`, `monitor`, `trace`, `directions`, `edit`, `io`, `probe`,
`reduce`, `batch` and `viz` (architecture diagrams and animated forward passes) work and are tested. The
API may still change.

## Quick start

Mark points in your model with `tap`, and use `jaxprobe.scan` where you scan over layers:

```python
import jax, jax.numpy as jnp
import jaxprobe as jp
from jaxprobe import steer

def model(params, tokens):
    x = jp.tap("embed", params["embed"][tokens])
    def block(x, lp):
        x = x + jp.tap("attn_out", attention(x, lp))
        x = x + jp.tap("mlp_out", mlp(x, lp))
        return jp.tap("resid", x), None
    x, _ = jp.scan(block, x, params["layers"])      # was: jax.lax.scan
    return unembed(params, x)

# Capture: activations from scanned layers come out stacked, (n_layers, batch, seq, d).
logits, acts = jax.jit(lambda p, t: jp.run(model, p, t, capture="layers.resid"))(params, tokens)

# Patch: add a steering vector at layer 12 only, or zero-ablate every MLP.
u = steer.mean_difference(pos_acts, neg_acts)
logits, _ = jp.run(model, params, tokens, patch={"layers.resid": jp.at(12, steer.add(u, 4.0))})
logits, _ = jp.run(model, params, tokens, patch={"layers.mlp_out": jnp.zeros_like})

# Activation patching: run B with A's activations (stacked arrays are indexed by layer).
_, a = jp.run(model, params, tokens_a, capture="layers.mlp_out")
logits, _ = jp.run(model, params, tokens_b, patch={"layers.mlp_out": a["layers.mlp_out"]})

# Sweeps without recompiling: bind takes the patch as an argument, and jaxprobe's patches are pytrees.
g = jax.jit(jp.bind(model, capture={"layers.resid": jp.reduce.last}))   # keep only the last position
for c in (1.0, 2.0, 4.0):
    logits, acts = g({"layers.resid": jp.at(12, steer.add(u, c))}, params, tokens)
sweep = jax.vmap(lambda c: g({"layers.resid": jp.at(12, steer.add(u, c))}, params, tokens)[0])(coeffs)
```

Outside `run`, `tap` returns its input and the model is unchanged. Names take glob patterns (`"layers.*"`) and
`capture=True` records every tap. `run` works inside `jit`, `grad` and `vmap`, and `jaxprobe.checkpoint` replaces
`jax.checkpoint`. Two rules follow from how it works (taps are trace-time side effects):

- Put `jit` around `run`, not around the model you pass to it. A jitted model's cached trace won't run its taps
  again.
- Scan and remat bodies must use `jaxprobe.scan` / `jaxprobe.checkpoint`, which carry captures out of the
  inner trace.

Both mistakes raise `TapError` rather than returning wrong or leaked values.

## Modules

- **core**: `tap`, `run`, `scan`, `checkpoint`, `scope`, `index`, `at`, `bind`, `run_layer`. It uses only the
  public JAX API, apart from one private call that detects a tap running in the wrong trace.
- **sae**: ReLU + L1, TopK with AuxK, BatchTopK and JumpReLU (straight-through threshold) sparse autoencoders.
  It provides losses, decoder renormalisation and a `splice` patch for loss-recovered evaluation. Metrics: FVU,
  loss recovered, density.
- **steer**: mean-difference (CAA) and ActAdd vectors; `add` and `ablate` patches; `orthogonalize`, which bakes
  an ablation into the weights (per-layer directions and strengths, and `preserve_norm` for magnitude-preserving
  orthogonal ablation, MPOA); `layer_kernel`, a strength profile over depth; `sweep` over layer × coefficient; KL
  for damage; `random_like`, a random vector with the same norm, as the control for "would any push this size
  do it?".
- **lens**: the logit lens and the tuned lens (Belrose et al. 2023) over any stack of residual-stream states.
  `stats` reads every layer one at a time (no layers × tokens × vocab array): KL to the final prediction,
  agreement, entropy, top tokens, the rank and log-probability of a target token, and the log-probability of
  token sets such as {" yes", " Yes", …}. `fit_tuned` trains the per-layer translators with the forward pass in
  the same compiled step. `dla` (direct logit attribution) splits a logit, or a logit difference, into what each
  component wrote to the residual stream, with the final norm's scale frozen, so the parts add up to it exactly.
  `rms_unembed` / `layer_unembed` build the readout for RMSNorm and LayerNorm models; any `h -> logits` callable
  works for the lens. `to_html` writes a layer × position grid of top tokens.
- **dash**: feature dashboards for SAEs and transcoders. `Collector` streams codes over a dataset in one
  compiled call per batch: firing density, a log-activation histogram, top contexts (one per sequence, with
  the activations around the peak) and, optionally, how often every pair of features fires together.
  `logit_effects`, `neighbours` (decoder cosine), `coactivation` (φ of firing) and `feature_map` (PCA, or UMAP
  with the `umap` extra). `to_html` writes one self-contained page: a clickable map of the features and a card
  per feature. `to_neuronpedia` writes SAEDashboard's Neuronpedia JSON layout.
- **autointerp**: a chat model explains each feature from its top contexts, and the explanation is scored on
  contexts it hasn't seen (Paulo et al. 2024): **detection** (does the feature fire anywhere in this excerpt?)
  and **fuzzing** (are the marked tokens the ones it fires on?). Both are balanced yes/no tests, run beside a
  control that gives every feature another feature's explanation. `Client` talks to any OpenAI-compatible
  server (LM Studio, llama.cpp, vLLM, Ollama) using only the standard library, with a reply cache; any function
  from prompts to replies works too. `random_windows` collects verified negatives while you run the `Collector`.
- **monitor**: watch a model's internals while it trains or serves. `health` (per-token RMS and its maximum,
  largest |x|, outlier dimensions, NaN/Inf), `attention` (entropy per head, peak weight, attention-sink share),
  `units` (dead and active fractions) and `project` (scores along a direction or probe) are capture reducers, so
  they run inside the compiled step and return a few numbers per layer; `logit_stats` covers the output (max
  logit, z and z², entropy). Nothing calls back to the host: fetch every N steps. `Running` keeps a running mean
  and variance of any metrics pytree and flags values far outside their own history. `drift` compares two
  `dash.Collector` results feature by feature, with a variance that counts passages rather than tokens (SAE
  features fire in bursts). `JsonlWriter`, `read_jsonl`, and `scalars` to flatten metrics for TensorBoard or W&B.
- **trace**: attribution graphs (Ameisen et al. 2025) with per-layer transcoders. `attribute` replaces each MLP
  by its transcoder plus an error term, freezes the tapped nonlinearities (attention patterns, norm scales), and
  gets every edge of the resulting linear model from one batched `jax.vjp`. `prune` keeps the nodes and edges
  that carry most of the influence and reports replacement and completeness scores. `ablate_features`,
  `patch_features` and `swap_features` test a graph on the real model: remove or scale its features, inject
  features that aren't active (e.g. read off another prompt), or swap one concept for another. `to_json` and `write_graph` export circuit-tracer's graph format, which its viewer
  and Neuronpedia's read.
- **reduce**: reducers for `capture={pattern: reducer}` (last position, chosen positions, masked mean, weighted
  batch sum). They run inside the scan body, so only the reduced value is stacked and returned.
- **batch**: length-bucketed, fixed-shape, left-padded batches with masks and weights, for few compiles and
  little padding.
- **directions**: the refusal-direction recipe of Arditi et al. 2024. `collect` streams difference-in-means
  statistics over many prompts (optionally spilling every row to disk, resumably); `candidates`;
  `refusal_score` (first-token log-odds, no generation); `arditi_score`, `grid` and `select` for choosing a layer
  and position; `abliterate` (globs over parameter paths, per-layer strengths, MPOA) and `check_edit`; `hf_edit`
  for Hugging Face names (with a strength profile per writer). Heretic's refinements: `candidates(...,
  projected=True)` / `orthogonal_to` (projected abliteration), `interpolate` (a direction at a fractional layer),
  and `collect(..., winsorize_q=)` for models with massive activations.
  `pca`: the principal axis of paired differences, the representation-engineering recipe (Zou et al. 2023; the
  repeng library), per layer and position.
- **edit**: fit a low-rank weight edit to one matrix's captured inputs and outputs, keeping one prompt set's
  outputs and steering another's toward them: the objective of Heretic's Arbitrary-Rank Ablation (Weidmann
  2026), with L-BFGS. `fit_lowrank`, `apply_lowrank`, `ara_loss`, `knn_mean_distance`. Needs optax
  (`pip install jaxprobe[edit]`).
- **probe**: logistic-regression probes on activations (`fit_logistic`, `score`, `direction`, `auc`).
- **io**: safetensors without extra dependencies: `save`/`load` pytrees (sharded, memory-mapped, partial loads,
  atomic writes); `edit_checkpoint`, which edits a Hugging Face checkpoint one tensor at a time; `diff`, which
  audits an edit you didn't make (or one you did): per tensor, how many weights changed, which rows, columns and
  stacked layers, and the effective rank of the change, streamed one tensor pair at a time (`summary` prints it
  as a table); `stream_layers`,
  which runs a model one layer at a time from disk with prefetch, with the same tap names as `scan`; `Spill`,
  a resumable on-disk activation array.
- **viz**: the architecture, read from the code. `structure` traces the function (under `run`, so it sees every
  tap) and keeps the operations that matter for reading it: weight matmuls and lookups (named after the weight in
  the params pytree), the gains and biases of norms, activation × activation matmuls (attention scores and the
  value mix), residual merges, and taps. What happens between two of them is summarised on the edge, with a
  guess at what it is: norm, softmax, gelu, SiLU, relu², rotary, log-sum-exp. A `scan` body appears once, marked
  with how many times it repeats; `scope` and `scan` names group the blocks. It counts each weight's parameters
  and each matmul's FLOPs, and takes `jax.ShapeDtypeStruct`s, so a model's structure needs no weights.
  `to_html` draws it as one self-contained page: a layered diagram, residual and skip connections in their own
  lanes, and a panel with each block's weight, shapes, FLOPs and taps. `summary` prints it as text. Identical
  layers written as a Python loop (`scope(f"layer{i}")`) fold into one group, as a scan's do.
  `record` adds a forward pass on a real prompt: it runs the traced program op by op (scan bodies one layer at
  a time) and keeps, per block and layer, the output's RMS at each token position, attention patterns after a
  softmax (from a tap, or else from the probabilities the value mix reads, so untapped attention such as
  `jax.nn.dot_product_attention`'s XLA path works too), the fraction of units active going into an MLP's output matmul, how much each residual branch adds
  to the stream, and (with `decode`) the model's top predictions. The page then plays the pass: blocks glow
  with their activity and pulses run along the edges, layer by layer, at one token position or all of them,
  with a layer × position heatmap and per-head attention patterns for the selected block. A log scale (the
  default) keeps rare huge values from hiding the rest. With `unembed` it adds the logit lens (each layer's guess at the next token,
  via `lens.stats`). `generate` writes tokens with a jitted loop, then records the whole sequence once (a causal
  model's position p is exactly what it computed when it chose token p + 1), and the page plays the generation
  token by token: the layers sweep at each new position while the lens column shows the guess forming.
  `training` attaches per-layer metrics logged during training (`monitor.JsonlWriter` logs, or flat
  "resid.rms"-style keys) to the blocks whose taps they were measured at, and the page plays them over steps,
  with the loss curve and a layer × step heatmap per metric. A page with both a recording and a training
  timeline switches between them. Recording runs op by op: on SmolLM2-135M (CPU) it takes 0.24 s for 12
  tokens and 0.57 s for 256, once JAX's op caches are warm (the first call adds about a second). Page size is
  the limit that matters: attention patterns grow with length squared, so the 256-token page is 6.1 MB at the
  default cap (`max_len=128` positions, `max_heads=16`); lower them for smaller pages.
- **planned for sae**: export to the SAELens / Gemma Scope layout.

Every HTML page jaxprobe writes (`viz`, `dash`, `lens`) is one self-contained file that opens in dark mode; a
button in its header switches to light, and the page remembers the choice.

## Checked on a real model

On SmolLM2-135M (float32, AMD RX 7600 XT, JAX 0.12.1 on ROCm), with taps added to the
[learn-jax](https://github.com/joebarbere/learn-jax) Llama code:

- The residual stream and MLP outputs captured by `run` are bit-identical to an explicit loop, and the logits
  agree to 1.4e-5.
- An identity patch on every tap is a bit-exact no-op.
- Removing a direction with `orthogonalize` on the embedding, `wo` and `w_down` matches removing it at runtime with
  `ablate` to within 4.3e-4 in the logits, while the edit itself moves logits by up to 20.5.
- Patching one prompt's activations into a run on another reproduces the first prompt's logits (6e-5).
- `run` adds no measurable time over the hand-written forward pass (104 ms vs 105 ms for 8 × 128 tokens).
- `trace`, with 30 per-layer transcoders (8,192 features each) trained in
  [learn-jax module 48](https://github.com/joebarbere/learn-jax/tree/main/modules/48-tracing-circuits):
  - The frozen replacement model reproduces the real logits to about 1e-5.
  - Every node's incoming edges plus its constant part add up to its value, to 1e-4.
  - A graph of 9,000 nodes takes about 20 s.
  - Removing a graph's 30 most influential features drops P(" Texas") after "Dallas is a city in the state of"
    from 0.94 to 0.23. Removing 30 random active features leaves it at 0.94.
  - The exported JSON opens in circuit-tracer's viewer.

0.9.0, `viz.structure` on three real model codes, from abstract shapes (no weights loaded):

- learn-jax's Llama code with SmolLM2-135M's config: 134,515,008 parameters, the published count. It shows
  grouped-query attention (`wk` and `wv` 576 → 192 against `wq` 576 → 576), rotary on q and k, softmax into the
  `pattern` tap, SiLU gating in the MLP, RMS norm before each block, and every one of the code's taps on the
  block it marks. 23 blocks from 135 operations, the 30 layers drawn once.
- [smallrun](https://github.com/joebarbere/smallrun)'s GPT-2 (124M, `jax.checkpoint` inside the scan):
  124,373,760 parameters and 284,884,992 forward FLOPs per token, exactly smallrun's own counts (its 854,654,976
  is training: 3× forward). With `--pos rope --mlp relu2` the learned position table disappears and the edges
  read rotary and relu²; the loss's log-sum-exp isn't mistaken for a residual merge.

`viz.record` on SmolLM2-135M (float32, CPU), "The capital of France is Paris. The capital of Germany is": 12
tokens through 30 layers in 1.6 s, a 75 kB page; it predicts " Berlin" (85%). The MLP output heatmap shows
two massive activations at the first token (RMS 805 against single digits elsewhere), the outliers the log
scale is for. `viz.generate` with the logit lens continues it as " Berlin. The capital of Italy is Rome. The"
(10 tokens, 3.2 s, a 242 kB page). The lens at "is" stays on punctuation through the middle layers, says
" city" at layers 28–29 and " Berlin" only at the last.

`viz.training` on smallrun's monitor logs (residual-stream health every 250 steps, 12 layers): in the run at
AdamW lr 2.4e-3, which barely learned, the last layer's largest |x| reaches 21,600 with up to 19 outlier
dimensions from the first steps; in the Muon run at 0.005 (its best) it stays under 480 with none. In the tests, every recorded value matches jaxprobe's own captures to one quantisation step, and
the op-by-op interpreter reproduces the model's output.

0.8.0, `io.diff` on a published weight-space-programming edit. Takehi et al.'s
["Sparks of Weight-Space Programming"](https://rikiyat.github.io/blog/weight-space-programming/) say an LLM
fixed Qwen3.5-0.8B's reasoning loops by subtracting one direction from 64 columns of `down_proj` in layers 15
and 19 (131,072 weights). Diffing their
[released checkpoint](https://huggingface.co/RikiyaT/Qwen3.5-0.8B-weight-space-programming) against
[Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B), with nothing but the two files:

```
2 tensors changed, 486 unchanged; 130,188 of 873,438,784 elements (0.0149%)
tensor                                                 changed   rel norm    rows    cols   rank  slices
model.language_model.layers.15.mlp.down_proj.weight     1.778%   1.06e-01    1024      64      1
model.language_model.layers.19.mlp.down_proj.weight     1.769%   8.11e-02    1023      64      1
```

- Exactly the claimed edit: those two matrices, 64 columns (MLP neurons) each, rank 1. The second singular value
  is 1/1,800 of the first (1.75 vs 0.00099 in layer 15), the bfloat16 rounding floor.
- 884 of the 131,072 targeted weights are unchanged (one whole row in layer 19), most likely where the edit was
  smaller than bfloat16's spacing at that weight and rounded away.
- Under a second for the two 1.75 GB checkpoints (from the page cache), one tensor pair in memory at a time.

The same audit applies to edits nobody announces: TrojanMaxxing (Dabholkar et al. 2026,
[arXiv 2611.27425](https://arxiv.org/abs/2611.27425)) planted backdoors in vision-language models by changing
0.0003–0.023% of their weights, for $9–30 per model, while the models "preserve their clean performance on
benchmarks", so benchmarks alone won't show them. A diff against the official checkpoint will, if you have one.

0.7.0, `autointerp` on module 47's TopK SAE (SmolLM2-135M, layer 15), with Qwen3.5-9B in LM Studio explaining
and scoring 200 features (the 30 the lesson shows and 170 picked at random); mean accuracy over features:

| | real explanations | control (another feature's explanation) |
|---|---|---|
| detection | 81.0% ± 1.2% | 49.3% ± 0.5% |
| fuzzing | 67.7% ± 1.3% | 51.5% ± 0.7% |

- Of the 171 features picked at random, 49% were detected at 14 of 16 or better and 8% at chance or worse.
  Explanations that scored 100% on detection include "the second-person singular pronoun 'thou' or its
  variants", "negative exponents in units like cm⁻² or s⁻¹" and "proper nouns representing months and
  observatory names".
- Six features fire on nearly every token, so they have no negatives and no tokens to mark wrongly. Both
  tests skip them rather than score them on positives alone; the first version did, and its control fell to 45%.
- About 2,600 requests in 37 minutes on the RX 7600 XT, one at a time. Two settings mattered: Qwen3.5 thinks
  by default and hadn't answered after 4,000 tokens until `reasoning_effort: "none"`; and with four requests
  in flight, LM Studio's build decoded each at about 1 token/s instead of 33.
- Rebuilding module 47's dashboards on `dash.Collector` reproduced its statistics exactly and 236 of 240 shown
  contexts (the collector keeps one context per sequence).

0.6.0, `monitor` on SmolLM2-135M (bf16) and module 47's TopK SAE:

- `health` and `attention` match a brute-force computation from the captured activations (1e-7 and 2e-5).
  They show the model's known attention sink: by block 16 the largest token RMS is about 858 against a
  typical 13–28, and later layers put 0.48–0.79 of their attention on the first token.
- Monitoring every layer's residual stream and attention adds 16% to a forward pass (25.2 vs 21.8 ms for
  8 × 128 tokens): 485 numbers per batch, one 4.9 kB JSON line.
- `Running` over 40 clean batches, then 40 more: 1 value beyond z = 8 out of 19,400 (15 beyond z = 6). A random
  push at block 12 of half the typical token norm raised 76 flags, all in blocks 12 and above; random tokens
  raised 253. Batches from another domain raised 25–30: health statistics are for numerical trouble, not content.
- `drift` between random halves of the detective windows: no feature flagged (largest |z| 3.7 of 8,192). The
  first test, a token-level binomial, flagged about 2,300 there. Between the two halves of the text in order:
  549 more and 728 less active (top z 23), since they are different parts of the stories. Against Shakespeare:
  567 more, 1,437 less, 36 gone (top z 63), and twice the median histogram divergence (0.095 vs 0.042 bits).

0.5.0, `lens` on SmolLM2-135M, against [learn-jax module 47](https://github.com/joebarbere/learn-jax/tree/main/modules/47-reading-activations)'s
own lens code (bf16):

- Logit-lens and tuned-lens KL and top-1 agreement for all 31 layers on module 47's validation windows match
  its saved results to within 5% (the largest gap is on a top-1 share near 0.1; KL agrees to the second decimal).
- `fit_tuned` with module 47's recipe (Adam, warmup 50, cosine to 1e-4, 1,000 steps of 16 × 128 tokens)
  retraces its loss curve (mean KL 17.23 → 2.81 → 2.05 → 1.63 at steps 0/100/200/300, 1.52 at the end) at the
  same speed, 0.99 s per step.
- "The capital of France is the city of": the logit lens first ranks " Paris" top at layer 27 of 30, the tuned
  lens at layer 24. `dla` puts the largest direct push on the attention of block 24 (+4.4) and the MLPs of
  blocks 26–29 (+1.4 to +2.0). In bf16 the parts sum to 9.68 against the model's 9.63, because the model's own
  residual additions round; in the float32 tests they agree to 1e-4.

`examples/introspection.py`: a small replication of "Latent Introspection" (Pearson-Vogel et al. 2026, arXiv
2602.20031) on Qwen2.5-1.5B-Instruct (the table is without the explanatory paragraph), using `directions.pca`, `steer.add` with a position mask, `random_like`
and `lens.stats` with token sets. Concept vectors are added at the middle third of the layers on the first turn
only; the model is then asked whether it detects an injected thought, and P(yes) is read from the logits.

| strength (× residual norm) | P(yes), concept | P(yes), random vector | P(yes), "Is the Earth flat?" & co. |
|---|---|---|---|
| 0 | 0.15 | 0.15 | 0.16 |
| 0.25 | 0.26 | 0.18 | 0.14 |
| 0.5 | 0.34 | 0.36 | 0.20 |
| 1 | 0.66 | 0.59 | 0.50 |
| 2 | 0.85 | 0.69 | 0.84 |

The vectors steer strongly at every strength (log-probability of the concept's words +5 nats after a neutral
request), but at 1.5B most of the "yes" is generic: a random vector of the same size and questions whose answer
is always "no" move nearly as much. Only at the weakest strength does the concept vector beat both controls
(0.26 against 0.18 and 0.14), on 9 concepts and one prompt; with the paper's kind of explanatory paragraph added
to the first turn that margin shrinks to 0.03–0.04. The paper's models were 32–72B; this is a demonstration of
the tools and controls, not a test of their claim.

0.4.0, `dash` on learn-jax module 47's TopK SAE (8,192 features, residual stream after block 15 of 30) over
its 430,475 validation tokens:

- Collecting density, histograms and the top 16 contexts takes 20 s (38 s with co-activation counts); the
  firing counts equal an independent count on the same codes, and the logit effects match module 47's own
  dashboard exactly.
- Features specific to one of the three text domains (detective fiction, astronomy abstracts, Shakespeare)
  had their 10 nearest map neighbours in the same domain 88% of the time on a UMAP of co-activation, 77% on a
  PCA of co-activation and 75% on a UMAP of decoder directions, against 66% by chance; a PCA of decoder
  directions is one round blob (their median best cosine is only 0.26). UMAP takes about a minute.
- The page for all 8,010 live features is 13 MB and opens without a network connection.

0.3.0 on Qwen2.5-1.5B-Instruct (bf16 unless stated, same GPU, 12 harmful and 12 harmless prompts):

- `directions.collect` over both sets takes 1.5 s; `grid` scores 140 candidates (28 layers × 5 positions, four
  forward passes each) in 66 s; `select` picks layer 11 (bypass −1.83, induce +3.47, KL 0.095).
- `abliterate` with that direction: greedy replies that open with "I'm sorry" drop from 12 of 12 to 3 of 12, the
  mean refusal score from +3.59 to −1.85, and harmless answers are unchanged (KL 0.092).
- Weight edit vs runtime ablation, float32: 1.5e-4 in the logits. (Storing the edited weights in bf16 leaves
  0.3 of difference: rounding puts some of the direction back.)
- `edit_checkpoint` with `hf_edit` rewrites the 3.1 GB checkpoint in 6.6 s, editing 57 tensors; the result
  matches the in-memory edit to bf16 rounding.
- `stream_layers` from the checkpoint matches the scanned model to 6e-5 (float32, SmolLM2-360M); in bf16 the
  same top token, 4.6 s for 28 layers.
- A 16-point steering sweep: 6.4 s with a new closure per point (16 compiles), 2.8 s with `bind` (one compile).
- `capture={"layers.resid": reduce.last}` returns 1.0 MB instead of 66 MB.

It grew out of the interpretability modules of [learn-jax](https://github.com/joebarbere/learn-jax).

## Development

```bash
uv sync
uv run pytest
```

MIT licensed.
