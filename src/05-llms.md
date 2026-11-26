---
title: LLMs
slug: llms
blurb: Inside large language models — transformer architecture, attention, tokenization, positional encoding, training stages, sampling, fine-tuning, quantization, KV cache, inference and model choice.
---
This track opens up the **large language model**: how text becomes tokens,
how a transformer turns tokens into a next-token prediction, how models are
trained and aligned, and what actually determines speed and cost at inference
time. Samples use `numpy` to build small, working versions of each piece.

```mermaid
flowchart LR
  T[Text] --> Tok[Tokenizer] --> E[Embeddings + positions]
  E --> B[N transformer blocks]
  B --> H[Output layer: score every token]
  H --> S[Sample next token]
  S -->|append and repeat| E
```

# 01 · What is an LLM

## In one line
A large language model is a neural network — almost always a decoder-only
transformer with billions of parameters — trained on vast text to **predict
the next token**, which turns out to be enough to write, summarise, translate,
code and reason.

## Why it matters
Knowing that an LLM is a next-token predictor explains both its powers
(fluency, broad knowledge, in-context learning) and its limits (hallucination,
no built-in memory between calls, sensitivity to phrasing).

## How it works
- **Large:** from ~1B to hundreds of billions of parameters (some use
  mixture-of-experts so only part of the network runs per token).
- **Language model:** assigns probabilities to sequences of tokens.
- **Life cycle:** pre-training on trillions of tokens ([[07]]) → instruction
  tuning ([[08]]) → preference tuning ([[09]]) → deployment, where it
  generates one token at a time ([[06]]).
- **Stateless:** each API call starts fresh; "memory" is whatever you put in
  the context window ([[10]]).

## Try it
A word-level n-gram "LLM" trained on three sentences — same interface as the
real thing: context in, next-token distribution out.

```python
from collections import Counter, defaultdict

corpus = "the cat sat on the mat . the dog sat on the rug . the cat ate the fish ."
words = corpus.split()
model = defaultdict(Counter)
for a, b, c in zip(words, words[1:], words[2:]):
    model[(a, b)][c] += 1                    # P(next | previous two words)

def next_token_probs(context):
    counts = model[tuple(context.split()[-2:])]
    total = sum(counts.values())
    return {w: round(n / total, 2) for w, n in counts.most_common()}

print(next_token_probs("the cat"))
print(next_token_probs("sat on"))
```

## Pitfalls
- Anthropomorphising: the model has no persistent memory or goals between calls.
- Expecting exact recall of facts; it stores patterns, not records.

## Check yourself
??? question "What single task is an LLM trained on during pre-training?"
    Predicting the next token.

??? question "Why does a chat model 'remember' earlier messages?"
    Because the application re-sends them in the context window each call.

## Related
[[02]] · [[06]] · [[generative-ai:01]]

# 02 · Transformer Architecture

## In one line
A decoder-only transformer turns token IDs into embeddings, passes them through
a stack of identical blocks (attention + feed-forward, each with residual
connections and normalisation), and projects the last layer back to a score
for every vocabulary token.

## Why it matters
Every modern LLM is a variation on this layout. Model cards speak its language
("32 layers, d_model 4096, 32 heads, GQA, RoPE, SwiGLU") — this page decodes it.

## How it works
For a sequence of `n` tokens:

1. **Embed:** `X = E[token_ids]` → shape `(n, d_model)`.
2. **For each of L blocks:**
   `X = X + Attention(Norm(X))` then `X = X + MLP(Norm(X))`
   (pre-norm residual layout, used by most modern LLMs).
3. **Final norm**, then **unembed:** `logits = X @ Wᵤ` → shape
   `(n, vocab_size)`; the last row predicts the next token.

Common modern details: **RMSNorm** instead of LayerNorm, **SwiGLU** MLPs,
**RoPE** positions ([[05]]), **grouped-query attention** (fewer key/value
heads to shrink the KV cache, [[15]]), and **mixture-of-experts** MLPs.

Parameter count is roughly `12 × L × d_model²` (plus embeddings) for a
classic layout — e.g. L=32, d=4096 gives ≈ 6.4B.

## Try it
A complete (tiny, untrained) forward pass:

```python
import numpy as np

rng = np.random.default_rng(0)
vocab, d, n_layers, n = 50, 16, 2, 5
E = rng.normal(0, 0.1, (vocab, d))

def rmsnorm(x): return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-6)
def softmax(x): x = x - x.max(-1, keepdims=True); e = np.exp(x); return e / e.sum(-1, keepdims=True)

layers = [{k: rng.normal(0, 0.1, s) for k, s in
           [("q", (d, d)), ("k", (d, d)), ("v", (d, d)), ("o", (d, d)), ("up", (d, 4 * d)), ("down", (4 * d, d))]}
          for _ in range(n_layers)]
mask = np.triu(np.full((n, n), -np.inf), 1)           # causal: no peeking at future tokens

ids = np.array([3, 14, 15, 9, 26])
x = E[ids]
for W in layers:
    h = rmsnorm(x)
    att = softmax((h @ W["q"]) @ (h @ W["k"]).T / np.sqrt(d) + mask) @ (h @ W["v"])
    x = x + att @ W["o"]                               # residual
    x = x + np.maximum(rmsnorm(x) @ W["up"], 0) @ W["down"]   # MLP + residual
logits = rmsnorm(x) @ E.T                              # tied unembedding
print(logits.shape, "-> next token id:", int(logits[-1].argmax()))
print("approx params:", sum(w.size for W in layers for w in W.values()) + E.size)
```

## Pitfalls
- Thinking bigger `d_model` and more layers always win — data and training
  compute matter just as much (scaling laws).
- Ignoring that context length affects memory via the KV cache, not parameters.

## Check yourself
??? question "What is the shape of the logits for n tokens?"
    (n, vocab_size); the last row is used to predict the next token.

??? question "What does grouped-query attention reduce?"
    The number of key/value heads, shrinking the KV cache and speeding inference.

## Related
[[03]] · [[05]] · [[generative-ai:04]]

# 03 · Attention Mechanism

## In one line
Attention computes, for every token, a weighted mix of other tokens' value
vectors, with weights from query–key similarity:
`softmax(QKᵀ/√d + mask)·V`, repeated across several heads.

## Why it matters
It is the only place tokens exchange information. Context length limits,
"lost in the middle", KV caching, FlashAttention and long-context tricks are
all about this one operation.

## How it works
- **Projections:** `Q = XW_q, K = XW_k, V = XW_v`.
- **Scores:** `QKᵀ/√d_head` — an `n × n` matrix.
- **Causal mask:** set scores for future positions to −∞ so token *i* sees
  only tokens ≤ *i*.
- **Softmax** each row → attention weights.
- **Mix:** `weights · V`.
- **Multi-head:** split `d_model` into `h` heads of size `d_model/h`, run in
  parallel, concatenate, project with `W_o`.

Cost: the `n × n` scores make compute and memory grow **quadratically** with
sequence length; FlashAttention computes the same result in tiles without
materialising the full matrix.

## Try it
Multi-head causal attention, checking the mask works:

```python
import numpy as np

rng = np.random.default_rng(0)
n, d, h = 4, 8, 2
X = rng.normal(size=(n, d))
Wq, Wk, Wv = (rng.normal(size=(d, d)) for _ in range(3))

def split(M): return M.reshape(n, h, d // h).transpose(1, 0, 2)   # (heads, n, d_head)
Q, K, V = split(X @ Wq), split(X @ Wk), split(X @ Wv)
scores = Q @ K.transpose(0, 2, 1) / np.sqrt(d // h)
scores += np.triu(np.full((n, n), -np.inf), 1)                     # causal mask
w = np.exp(scores - scores.max(-1, keepdims=True)); w /= w.sum(-1, keepdims=True)
out = (w @ V).transpose(1, 0, 2).reshape(n, d)

print("head 0 weights (rows = query position):")
print(w[0].round(2))          # upper triangle is all zeros
print(out.shape)
```

## Pitfalls
- Forgetting the mask when training a generator — the model learns to copy the
  answer from the future.
- Assuming long context is free; it is quadratic without special kernels.

## Check yourself
??? question "Why is the upper triangle of the weights zero?"
    The causal mask prevents tokens attending to later positions.

??? question "How does compute scale with sequence length in standard attention?"
    Quadratically (n²).

## Related
[[generative-ai:05]] · [[15]] · [[02]]

# 04 · Tokenization (BPE)

## In one line
Byte-Pair Encoding builds a vocabulary by starting from bytes/characters and
**repeatedly merging the most frequent adjacent pair**, so common words become
single tokens and rare words split into pieces.

## Why it matters
BPE (and relatives like Unigram/SentencePiece) decides how many tokens your
text costs, how well a model handles other languages and code, and why models
stumble on spelling and arithmetic.

## How it works
Training:

1. Start with each word as a sequence of symbols (bytes in byte-level BPE, so
   any text is representable — no "unknown" token).
2. Count all adjacent pairs across the corpus.
3. Merge the most frequent pair into a new symbol; record the merge.
4. Repeat until the vocabulary reaches the target size (e.g. 32k–200k).

Encoding new text applies the learned merges in order. Numbers are often split
into digit groups, and leading spaces are usually part of the token
(`" the"` ≠ `"the"`).

## Try it
Train BPE on a tiny corpus and watch merges form sub-words:

```python
from collections import Counter

corpus = ["low", "lower", "lowest", "newer", "newest", "wider"] * 3
words = Counter(tuple(w) + ("</w>",) for w in corpus)

def best_pair(words):
    pairs = Counter()
    for w, c in words.items():
        for a, b in zip(w, w[1:]):
            pairs[(a, b)] += c
    return pairs.most_common(1)[0][0]

def merge(words, pair):
    out = Counter()
    for w, c in words.items():
        new, i = [], 0
        while i < len(w):
            if i < len(w) - 1 and (w[i], w[i + 1]) == pair:
                new.append(w[i] + w[i + 1]); i += 2
            else:
                new.append(w[i]); i += 1
        out[tuple(new)] += c
    return out

for step in range(6):
    p = best_pair(words)
    words = merge(words, p)
    print(f"merge {step + 1}: {p}")
print(sorted(words))
```

## Pitfalls
- Assuming token counts transfer between models — each tokenizer differs.
- Forgetting that non-English text often costs 1.5–3× more tokens.

## Check yourself
??? question "Why does byte-level BPE never need an 'unknown' token?"
    Every string is a sequence of bytes, which are all in the base vocabulary.

??? question "What does each BPE training step do?"
    Merges the most frequent adjacent symbol pair into a new token.

## Related
[[generative-ai:06]] · [[10]] · [[02]]

# 05 · Positional Encoding

## In one line
Attention by itself ignores order, so models add **position information** —
originally sinusoidal vectors, today usually **RoPE**, which rotates query and
key vectors by an angle that depends on position.

## Why it matters
Without positions, "dog bites man" and "man bites dog" look identical.
Positional schemes also decide how well a model handles long contexts and how
context windows get extended after training.

## How it works
- **Sinusoidal (2017):** add fixed sin/cos waves of different frequencies to
  embeddings.
- **Learned absolute:** a trainable vector per position (GPT-2); cannot go
  past the trained maximum.
- **RoPE (rotary):** rotate pairs of dimensions in Q and K by `position × θ`.
  The dot product then depends only on the **relative** distance between
  tokens. Context extension methods (position interpolation, NTK scaling,
  YaRN) rescale these angles.
- **ALiBi:** add a distance-based penalty directly to attention scores.

## Try it
Show RoPE's key property: the score depends on relative, not absolute,
position.

```python
import numpy as np

def rope(x, pos, base=10000):
    d = len(x)
    theta = pos / base ** (np.arange(0, d, 2) / d)
    cos, sin = np.cos(theta), np.sin(theta)
    x1, x2 = x[0::2], x[1::2]
    out = np.empty_like(x)
    out[0::2], out[1::2] = x1 * cos - x2 * sin, x1 * sin + x2 * cos
    return out

rng = np.random.default_rng(0)
q, k = rng.normal(size=8), rng.normal(size=8)
for qpos, kpos in [(5, 3), (105, 103), (1005, 1003)]:      # same distance (2)
    print(qpos, kpos, round(float(rope(q, qpos) @ rope(k, kpos)), 6))
```

All three scores match: only the distance (2) matters.

## Pitfalls
- Running a model past its trained context length without a supported
  extension method — quality collapses.

## Check yourself
??? question "Why is attention order-blind without positions?"
    It is a weighted sum over a set; permuting tokens permutes outputs identically.

??? question "What does RoPE make the q·k score depend on?"
    The relative distance between the two positions.

## Related
[[02]] · [[10]] · [[03]]

# 06 · Next-Token Prediction

## In one line
At each step the model outputs a probability for every token; one is chosen
(greedily or by sampling), appended to the input, and the process repeats —
this **autoregressive** loop produces all generated text.

## Why it matters
It explains streaming (tokens appear one by one), why output length drives
latency, why early mistakes snowball, and why training on "predict the next
token" yields so many skills.

## How it works
- **Training:** for each position, the loss is cross-entropy
  `−log P(actual next token)`; all positions train in parallel thanks to the
  causal mask ([[03]]).
- **Inference:** a loop — forward pass → logits → softmax → pick a token → append
  → repeat until an end token or limit.
- **Decoding strategies:** greedy, sampling with temperature / top-k / top-p
  ([[11]]), beam search (rare for chat).
- **Perplexity** = `exp(average loss)`: how "surprised" the model is; lower is
  better.

## Try it
The autoregressive loop and the training loss on a toy model:

```python
import numpy as np

vocab = ["<s>", "I", "like", "green", "tea", "</s>"]
# toy "model": a fixed table of next-token probabilities by previous token
P = {"<s>": [0, .9, .05, .0, .05, 0], "I": [0, 0, .9, .05, .05, 0], "like": [0, 0, 0, .6, .4, 0],
     "green": [0, 0, 0, 0, .9, .1], "tea": [0, 0, 0, 0, 0, 1.0]}

tokens = ["<s>"]
while tokens[-1] != "</s>" and len(tokens) < 10:
    probs = np.array(P[tokens[-1]])
    tokens.append(vocab[int(probs.argmax())])          # greedy decoding
print(" ".join(tokens))

target = ["I", "like", "green", "tea", "</s>"]
losses = [-np.log(P[prev][vocab.index(nxt)]) for prev, nxt in zip(["<s>"] + target, target)]
print("avg loss:", round(float(np.mean(losses)), 3), "perplexity:", round(float(np.exp(np.mean(losses))), 3))
```

## Pitfalls
- Asking for "reasoning after the answer" — the answer tokens are already
  committed. Ask for reasoning first ([[prompt-engineering:07]]).

## Check yourself
??? question "Why does longer output mean longer latency?"
    Each output token needs its own forward pass, done sequentially.

??? question "What does a perplexity of 1 mean?"
    The model assigns probability 1 to every actual next token — perfect prediction.

## Related
[[11]] · [[16]] · [[19]]

# 07 · Pre-training

## In one line
Pre-training is the expensive first stage: train a randomly initialised
transformer on **trillions of tokens** of web text, books, code and more to
predict the next token, producing a **base model**.

## Why it matters
Nearly all of a model's knowledge and raw capability comes from pre-training.
It costs from millions to hundreds of millions of dollars in compute — why only
a few organisations train frontier models from scratch.

## How it works
1. **Data:** crawl, filter (quality classifiers, dedupe, remove toxic/PII
   content), mix sources (web, code, maths, books, multilingual).
2. **Tokenize** everything ([[04]]).
3. **Train:** next-token loss, AdamW optimiser, learning-rate warmup + decay,
   thousands of GPUs/TPUs with data, tensor and pipeline parallelism.
4. **Scaling laws:** loss falls predictably with parameters, data and
   compute. The "Chinchilla" result: compute-optimal training uses roughly
   **20 tokens per parameter**; modern models often train far beyond that to
   be cheaper at inference.
5. **Compute estimate:** training FLOPs ≈ `6 × parameters × tokens`.

## Try it

```python
def training_flops(params, tokens): return 6 * params * tokens

def gpu_days(flops, gpu_flops=1e15, utilisation=0.4):   # ~1 PFLOP/s peak per modern GPU (bf16, approx.)
    return flops / (gpu_flops * utilisation) / 86_400

for name, p, t in [("1B model, 20B tokens", 1e9, 20e9),
                   ("8B model, 15T tokens", 8e9, 15e12),
                   ("70B model, 15T tokens", 70e9, 15e12)]:
    f = training_flops(p, t)
    print(f"{name:>22}: {f:.1e} FLOPs ≈ {gpu_days(f):,.0f} GPU-days")
```

(Hardware numbers are rough; the point is the scale.)

## Pitfalls
- Thinking pre-training data is "the internet" unfiltered — data curation is a
  major part of model quality.
- Confusing a base model with a chat model; base models just continue text.

## Check yourself
??? question "What is the rough compute formula for training?"
    About 6 × parameters × training tokens FLOPs.

??? question "What did the Chinchilla result suggest?"
    About 20 training tokens per parameter for compute-optimal training.

## Related
[[08]] · [[generative-ai:09]] · [[01]]

# 08 · Instruction Tuning

## In one line
Instruction tuning (supervised fine-tuning, SFT) trains a base model on many
**(instruction, ideal response)** examples so it learns to follow requests and
respond as an assistant.

## Why it matters
It turns a text-continuer into something you can ask. Ask a base model "Write
a haiku about rain" and it may continue with more questions; an instruction-
tuned model writes the haiku.

## How it works
- **Data:** tens of thousands to millions of examples, human-written and
  increasingly model-generated and filtered; covering chat, coding, maths,
  refusals, tool use.
- **Chat template:** special tokens mark roles (`system`, `user`,
  `assistant`); the model learns this format.
- **Loss masking:** compute loss **only on assistant tokens**, so the model
  learns to respond, not to imitate users.
- Usually followed by preference tuning ([[09]]).

## Try it
Building the loss mask over a chat-formatted example:

```python
example = [("system", "You are helpful."), ("user", "Capital of Japan?"), ("assistant", "Tokyo.")]

tokens, train_on = [], []
for role, text in example:
    piece = [f"<|{role}|>"] + text.split() + ["<|end|>"]
    tokens += piece
    train_on += [role == "assistant"] * len(piece)

for tok, flag in zip(tokens, train_on):
    print(f"{tok:>14} {'LOSS' if flag else '-'}")
```

## Pitfalls
- Training on user turns too, so the model starts writing user messages.
- Using the wrong chat template at inference — quality drops sharply.

## Check yourself
??? question "Which tokens contribute to the SFT loss?"
    Only the assistant's response tokens.

??? question "What is a chat template?"
    The model-specific format with special tokens that marks each role's message.

## Related
[[09]] · [[13]] · [[generative-ai:09]]

# 09 · RLHF and DPO

## In one line
**RLHF** trains a reward model on human preference pairs and then optimises the
LLM with reinforcement learning to score highly; **DPO** reaches a similar goal
by optimising directly on preference pairs, with no separate reward model or RL
loop.

## Why it matters
Preference tuning makes models more helpful, honest and harmless — and shapes
their personality (tone, verbosity, refusals). It is also where sycophancy and
reward hacking can creep in.

## How it works
**RLHF (classic, e.g. InstructGPT):** SFT model → collect comparisons → train
reward model `r(x, y)` → optimise with PPO to maximise
`r(x, y) − β·KL(policy ‖ reference)`.

**DPO:** for each pair (chosen `y_w`, rejected `y_l`), minimise

`−log σ(β·[(log π(y_w) − log π_ref(y_w)) − (log π(y_l) − log π_ref(y_l))])`

i.e. raise the chosen answer's probability relative to the reference model
more than the rejected one's. Simpler and stable; widely used. Variants: IPO,
KTO, ORPO, SimPO.

**RL with verifiable rewards:** for maths and code, rewards come from checking
answers or running tests — key to reasoning models ([[19]]).

## Try it
The DPO loss for one pair, as the policy learns to prefer the chosen answer:

```python
import math

def dpo_loss(lp_w, lp_l, ref_w, ref_l, beta=0.1):
    margin = beta * ((lp_w - ref_w) - (lp_l - ref_l))
    return -math.log(1 / (1 + math.exp(-margin)))

ref_w, ref_l = -12.0, -11.0          # reference model slightly prefers the rejected answer
for lp_w, lp_l in [(-12.0, -11.0), (-10.0, -13.0), (-8.0, -16.0)]:
    print(f"policy logp chosen={lp_w}, rejected={lp_l}: loss={dpo_loss(lp_w, lp_l, ref_w, ref_l):.3f}")
```

## Pitfalls
- Over-optimising a reward model → verbose, flattering answers.
- Preference data with inconsistent labeller guidelines.

## Check yourself
??? question "What does the KL penalty in RLHF prevent?"
    The policy drifting too far from the reference model (and exploiting the reward model).

??? question "What does DPO remove from the RLHF pipeline?"
    The separate reward model and the RL optimisation loop.

## Related
[[generative-ai:18]] · [[08]] · [[19]]

# 10 · Context Window

## In one line
The context window is the maximum number of tokens a model can attend to in one
forward pass — prompt plus generated output — set by its training and
positional scheme.

## Why it matters
It bounds what you can include (documents, history, tool definitions) and
drives memory use (KV cache, [[15]]) and latency (prefill, [[16]]). Knowing
how models actually use long contexts helps you design prompts and RAG.

## How it works
- Trained at some length, often extended later with positional tricks
  ([[05]]) and long-document fine-tuning.
- **Effective** context is often shorter than the advertised maximum:
  benchmarks like "needle in a haystack" (simple) and RULER (harder,
  multi-hop) show degradation on complex long-context tasks.
- **Lost in the middle:** information at the very start and end is used more
  reliably than in the middle.
- Memory: KV cache grows linearly with context length — long contexts can need
  more GPU memory than the weights.

## Try it
Estimate KV-cache memory for a long context:

```python
def kv_cache_gb(layers, kv_heads, head_dim, context, bytes_per=2, batch=1):
    return 2 * layers * kv_heads * head_dim * context * bytes_per * batch / 1e9   # 2 = keys + values

# A typical 8B-class model with grouped-query attention (8 KV heads)
for ctx in (8_000, 32_000, 128_000):
    print(f"{ctx:>7} tokens: {kv_cache_gb(32, 8, 128, ctx):.1f} GB per sequence")
```

## Pitfalls
- Treating "supports 1M tokens" as "reasons equally well over 1M tokens".
- Placing the key instruction in the middle of a huge prompt.

## Check yourself
??? question "Why can long contexts need more memory than the model weights?"
    The KV cache grows with context length and batch size.

??? question "Where in a long prompt is information used least reliably?"
    The middle.

## Related
[[generative-ai:12]] · [[15]] · [[rag:15]]

# 11 · Temperature, Top-k/p

## In one line
Decoding settings reshape the next-token distribution before sampling:
**temperature** sharpens or flattens it, **top-k** keeps only the k most likely
tokens, **top-p** keeps the smallest set covering probability p.

## Why it matters
They trade reliability for diversity. Data extraction and code want
near-greedy decoding; brainstorming and creative writing want more randomness.
Wrong settings cause repetition, incoherence or brittle formats.

## How it works
Order of operations in most samplers:

1. `logits / temperature`
2. **top-k:** drop all but the k highest logits
3. **top-p:** of what remains, keep the smallest prefix (by probability) with
   cumulative probability ≥ p
4. renormalise and sample

Other knobs: **min-p** (drop tokens below `min_p × max_prob`),
**frequency/presence penalties** (discourage repetition), **seed** (best-effort
reproducibility), **stop sequences**.

## Try it

```python
import numpy as np

rng = np.random.default_rng(0)
vocab = np.array(["the", "a", "my", "this", "one", "zebra"])
logits = np.array([2.0, 1.6, 1.0, 0.8, 0.3, -2.0])

def sample(T=1.0, k=None, p=None, n=1000):
    z = logits / T
    if k: z = np.where(z >= np.sort(z)[-k], z, -np.inf)
    probs = np.exp(z - z.max()); probs /= probs.sum()
    if p:
        order = np.argsort(-probs); cum = np.cumsum(probs[order])
        keep = order[: np.searchsorted(cum, p) + 1]
        mask = np.zeros_like(probs); mask[keep] = 1
        probs = probs * mask / (probs * mask).sum()
    draws = rng.choice(vocab, size=n, p=probs)
    return {str(w): int((draws == w).sum()) for w in vocab if (draws == w).any()}

print("T=0.3      :", sample(T=0.3))
print("T=1.0      :", sample())
print("T=1.0 k=2  :", sample(k=2))
print("T=1.0 p=0.8:", sample(p=0.8))
```

## Pitfalls
- Very low top-p plus low temperature → repetitive loops in long outputs.
- Some APIs/models ignore or restrict these parameters (notably reasoning
  models) — check documentation.

## Check yourself
??? question "In which order are temperature and top-p usually applied?"
    Temperature first, then top-k/top-p filtering, then sampling.

??? question "Which setting would drop 'zebra' in the example?"
    Low temperature, top-k=2..5, or top-p below ~0.99.

## Related
[[generative-ai:11]] · [[06]] · [[prompt-engineering:16]]

# 12 · Hallucinations

## In one line
LLM hallucinations are confident outputs not supported by facts or the given
context; they arise because training rewards plausible continuations, and
because models are often rewarded for guessing rather than abstaining.

## Why it matters
They are the main barrier to trusting LLMs. Understanding their causes points
to the right mitigation instead of hoping a bigger model fixes it.

## How it works
Types:

- **Factual:** contradicts the world (wrong date, invented paper).
- **Faithfulness:** contradicts or goes beyond the provided context (bad RAG
  answers, summaries adding facts).

Causes: knowledge gaps and rare facts; training/eval incentives that reward a
guess over "I don't know"; decoding randomness; misleading prompts; long
contexts where evidence is missed.

Mitigations: retrieval and grounding ([[rag:16]]); explicit permission to
abstain; tool use for exact facts; lower temperature for factual tasks;
self-consistency checks (sample several times — disagreement signals
uncertainty, [[prompt-engineering:14]]); evals that penalise confident errors
more than abstentions.

## Try it
Self-consistency as an uncertainty signal: agreement across samples.

```python
from collections import Counter

def consistency(samples):
    answer, count = Counter(samples).most_common(1)[0]
    return answer, count / len(samples)

well_known = ["Paris", "Paris", "Paris", "Paris", "Paris"]
obscure = ["1847", "1852", "1847", "1861", "1839"]
for name, s in [("capital of France", well_known), ("founding year of a tiny museum", obscure)]:
    ans, agree = consistency(s)
    flag = "OK" if agree >= 0.8 else "LOW CONFIDENCE - verify or abstain"
    print(f"{name}: {ans} (agreement {agree:.0%}) {flag}")
```

## Pitfalls
- Grading only accuracy, which rewards guessing; track abstention and
  confident-error rates too.

## Check yourself
??? question "What is a faithfulness hallucination?"
    Output that contradicts or adds to the provided source context.

??? question "How can multiple samples signal hallucination risk?"
    Low agreement among samples suggests the model is uncertain.

## Related
[[generative-ai:13]] · [[rag:16]] · [[20]]

# 13 · Fine-tuning and LoRA

## In one line
Fine-tuning updates a pre-trained model on your data; **LoRA** does it cheaply
by freezing the original weights and learning small low-rank matrices `A·B`
added to selected layers.

## Why it matters
Full fine-tuning of a 7B model needs many GPUs' worth of memory for weights,
gradients and optimiser states. LoRA (and **QLoRA**, LoRA on a 4-bit
quantised base) makes it feasible on a single GPU, and adapters are small
files you can swap per task.

## How it works
For a weight matrix `W` (d × k), LoRA learns `ΔW = B·A` with `B` (d × r) and
`A` (r × k), rank `r` like 8–64. Forward pass: `h = Wx + (α/r)·B·A·x`.
Trainable parameters drop from `d·k` to `r·(d + k)`. `B` starts at zero so
training starts from the original model. After training you can merge `ΔW`
into `W`.

When to fine-tune: consistent format/style, domain jargon, a narrow task at
lower cost/latency, or distilling a large model into a small one. When **not**:
to add frequently changing knowledge (use RAG).

## Try it

```python
import numpy as np

d, k, r, alpha = 4096, 4096, 16, 32
full = d * k
lora = r * (d + k)
print(f"full: {full:,} params  LoRA r={r}: {lora:,} params ({lora / full:.2%})")

rng = np.random.default_rng(0)
W = rng.normal(size=(8, 8)); A = rng.normal(size=(2, 8)) * 0.01; B = np.zeros((8, 2))
x = rng.normal(size=8)
print("output unchanged at init:", np.allclose(W @ x + (alpha / 2) * B @ A @ x, W @ x))
```

## Pitfalls
- Too high a learning rate or too many epochs → overfitting, forgetting.
- Evaluating only on training-like examples; keep a held-out set.

## Check yourself
??? question "Why initialise B to zero?"
    So the adapted model starts exactly equal to the base model.

??? question "What is QLoRA?"
    LoRA training on top of a 4-bit quantised, frozen base model.

## Related
[[generative-ai:09]] · [[14]] · [[08]]

# 14 · Quantization

## In one line
Quantization stores weights (and sometimes activations or KV cache) in fewer
bits — 8, 4 or even fewer instead of 16 — cutting memory and often speeding up
inference, at a small cost in accuracy.

## Why it matters
It is what lets a 70B model fit on one or two GPUs, or a 7B model run on a
laptop. Memory bandwidth limits generation speed ([[16]]), so smaller weights
often mean faster tokens.

## How it works
- **Memory:** params × bits / 8. A 7B model: ~14 GB at 16-bit, ~7 GB at 8-bit,
  ~3.5–4 GB at 4-bit.
- **How:** map float values to integers with a **scale** (and maybe a
  zero-point), usually per **group** of e.g. 64–128 weights to limit error.
- **Methods:** round-to-nearest; GPTQ and AWQ (use calibration data to choose
  what to protect); GGUF formats (llama.cpp) with many variants; FP8 on newer
  GPUs.
- **Trade-off:** 8-bit is usually near-lossless; 4-bit is a popular sweet spot;
  below ~3 bits quality drops noticeably.

## Try it
Group-wise 4-bit quantization and the error it introduces:

```python
import numpy as np

rng = np.random.default_rng(0)
w = rng.normal(0, 0.02, size=4096).astype(np.float32)

def quantize(w, bits=4, group=128):
    qmax = 2 ** (bits - 1) - 1
    out = np.empty_like(w)
    for i in range(0, len(w), group):
        g = w[i:i + group]
        scale = np.abs(g).max() / qmax
        out[i:i + group] = np.clip(np.round(g / scale), -qmax - 1, qmax) * scale
    return out

for bits in (8, 4, 3):
    err = np.abs(quantize(w, bits) - w).mean() / np.abs(w).mean()
    print(f"{bits}-bit: mean relative error {err:.1%}")
print("7B model memory: fp16 %.1f GB, int4 %.1f GB" % (7e9 * 2 / 1e9, 7e9 * 0.5 / 1e9))
```

The per-weight error at 4 bits looks large, but rounding errors are random and
largely cancel inside matrix products, and methods like GPTQ/AWQ protect the
weights that matter most — so model-level quality loss at 4-bit is usually
small. At 3 bits it starts to show.

## Pitfalls
- Comparing models at different quantisation levels without saying so.
- Assuming quantisation always speeds things up — it depends on kernels and
  hardware.

## Check yourself
??? question "Roughly how much memory does a 13B model need at 4-bit?"
    About 6.5–7.5 GB for weights (plus KV cache and overhead).

??? question "Why quantise per group rather than per tensor?"
    One outlier would otherwise blow up the scale for every weight, increasing error.

## Related
[[16]] · [[18]] · [[vector-databases:09]]

# 15 · KV Cache

## In one line
The KV cache stores each layer's **keys and values** for tokens already
processed, so generating the next token only computes attention for the new
token instead of reprocessing the whole sequence.

## Why it matters
It is why generation is feasible at all — and why long contexts and many
concurrent users eat GPU memory. Prompt caching, paged attention (vLLM) and
grouped-query attention are all about managing it.

## How it works
- **Prefill:** process the prompt once, store K and V for every layer and
  token.
- **Decode:** for each new token, compute its Q, K, V; append K, V to the
  cache; attend over the cached keys/values.
- **Size:** `2 × layers × kv_heads × head_dim × tokens × bytes` per
  sequence ([[10]]).
- **Optimisations:** GQA/MQA (fewer KV heads), KV-cache quantisation,
  **PagedAttention** (allocate in pages like virtual memory), **prefix/prompt
  caching** (reuse the cache for a shared prompt prefix across requests).

## Try it
Verify that incremental decoding with a cache gives the same result as full
recomputation:

```python
import numpy as np

rng = np.random.default_rng(0)
d = 8
Wq, Wk, Wv = (rng.normal(size=(d, d)) for _ in range(3))
xs = rng.normal(size=(6, d))           # embeddings of 6 tokens

def attend(q, K, V):
    s = K @ q / np.sqrt(d); w = np.exp(s - s.max()); w /= w.sum()
    return w @ V

full_last = attend(xs[-1] @ Wq, xs @ Wk, xs @ Wv)      # recompute everything

K_cache, V_cache = [], []
for x in xs:                                          # one token at a time
    K_cache.append(x @ Wk); V_cache.append(x @ Wv)    # only new K, V computed
    out = attend(x @ Wq, np.array(K_cache), np.array(V_cache))
print("same result:", np.allclose(out, full_last))
```

## Pitfalls
- Sizing GPU memory for weights only; the cache for many users can dominate.
- Changing the start of a prompt every request, defeating prefix caching.

## Check yourself
??? question "What is stored in the KV cache?"
    Keys and values for every layer and every processed token.

??? question "How do you benefit from provider prompt caching?"
    Keep a stable, identical prefix (system prompt, tools, documents) at the start of requests.

## Related
[[16]] · [[10]] · [[ai-agents:20]]

# 16 · Inference and Latency

## In one line
LLM latency has two phases: **prefill** (process the prompt, compute-bound,
sets time-to-first-token) and **decode** (generate tokens one by one,
memory-bandwidth-bound, sets tokens per second).

## Why it matters
Users feel time-to-first-token (TTFT) and streaming speed. Cost and capacity
depend on throughput. Knowing which phase dominates tells you what to optimise.

## How it works
Key metrics:

| Metric | Meaning |
|---|---|
| **TTFT** | time to first token — mostly prefill + queueing |
| **TPOT / ITL** | time per output token — decode speed |
| **Total latency** | ≈ TTFT + output_tokens × TPOT |
| **Throughput** | tokens/second across all users |

Decode is bound by memory bandwidth: each token reads all weights once, so
roughly `tokens/s ≈ bandwidth / model_bytes` for a single stream.

Levers: smaller or quantised models ([[14]]); fewer output tokens (the biggest
one); prompt caching; **continuous batching** and PagedAttention (vLLM, TGI,
SGLang, TensorRT-LLM); **speculative decoding** (a small draft model proposes
tokens, the big model verifies several at once); streaming to improve
perceived latency.

## Try it

```python
def estimate_latency(prompt_tokens, output_tokens, prefill_tps=5_000, decode_tps=60, queue_s=0.1):
    ttft = queue_s + prompt_tokens / prefill_tps
    return round(ttft, 2), round(ttft + output_tokens / decode_tps, 2)

for p, o in [(500, 100), (20_000, 100), (500, 1_500)]:
    ttft, total = estimate_latency(p, o)
    print(f"prompt {p:>6}, output {o:>5}: TTFT {ttft}s, total {total}s")

bandwidth_gb_s, model_gb = 1000, 16      # ~16 GB = 8B params at 16-bit
print("decode upper bound ≈", bandwidth_gb_s / model_gb, "tokens/s per stream")
```

Notice how output length, not prompt length, dominates total time.

## Pitfalls
- Optimising prompt length when output length is the real cost.
- Measuring averages only; track p95/p99 latency.

## Check yourself
??? question "Which phase is memory-bandwidth-bound?"
    Decode.

??? question "How does speculative decoding speed things up?"
    A small model drafts several tokens; the large model verifies them in one pass.

## Related
[[15]] · [[14]] · [[ai-agents:20]]

# 17 · Open vs Closed Models

## In one line
**Closed** models are used through a provider's API (weights private); **open-
weight** models publish their weights so you can run, inspect and fine-tune them
yourself, under licences that vary from permissive to restrictive.

## Why it matters
The choice affects capability, cost, privacy, control, compliance and vendor
lock-in. Many teams use both: closed frontier models for the hardest tasks,
open models for high-volume, private or offline workloads.

## How it works

| | Closed (API) | Open-weight (self-host) |
|---|---|---|
| Capability | usually the frontier | close behind, sometimes leading at a given size |
| Setup | API key | GPUs/serving stack, or a hosting provider |
| Cost shape | per token | per GPU-hour (cheap at high, steady volume) |
| Data control | provider's terms | stays in your environment |
| Customisation | prompting, sometimes fine-tuning APIs | full fine-tuning, quantisation, inspection |
| Updates | provider changes versions | you pin versions |

"Open" is not binary: open weights ≠ open training data or code. Read the
licence (commercial use, user thresholds, acceptable-use policies).

## Try it
A break-even sketch between per-token API pricing and a self-hosted GPU
(illustrative numbers — plug in real quotes):

```python
def monthly_api_cost(tokens_per_month, usd_per_million): return tokens_per_month / 1e6 * usd_per_million

def monthly_selfhost_cost(gpus, usd_per_gpu_hour, ops_overhead=1.3):
    return gpus * usd_per_gpu_hour * 730 * ops_overhead

for monthly_tokens in (50e6, 500e6, 5e9):
    api = monthly_api_cost(monthly_tokens, usd_per_million=1.0)
    own = monthly_selfhost_cost(gpus=1, usd_per_gpu_hour=2.5)
    print(f"{monthly_tokens / 1e6:>6.0f}M tokens/month: API ${api:,.0f} vs self-host ${own:,.0f}")
```

## Pitfalls
- Comparing only token prices, ignoring engineering and ops time.
- Assuming "open" means free for any commercial use.

## Check yourself
??? question "Name two reasons to choose an open-weight model."
    Data must stay in your environment; heavy fine-tuning; high steady volume; offline use; version control.

??? question "Does open weights imply open training data?"
    No.

## Related
[[18]] · [[generative-ai:08]] · [[20]]

# 18 · Small Language Models

## In one line
Small language models (roughly under ~10B parameters, often 1–4B) trade some
breadth for **speed, low cost and the ability to run on-device**, and can match
much larger models on narrow tasks.

## Why it matters
Many production tasks — classification, extraction, routing, autocomplete,
summarising short texts — don't need a frontier model. SLMs run on phones,
laptops and cheap GPUs, keep data local and respond in milliseconds.

## How it works
How small models get good:

- **High-quality, curated and synthetic data** (textbook-style data).
- **Distillation:** train the small model on a large model's outputs or
  probability distributions.
- **Over-training:** far more tokens per parameter than compute-optimal.
- **Task fine-tuning** (LoRA, [[13]]) for one job.

Deployment: quantise to 4-bit ([[14]]) and run with llama.cpp, Ollama, MLX,
ONNX Runtime or on-device NPUs.

A common architecture: **cascade** — the SLM handles easy requests and escalates
uncertain ones to a large model.

## Try it

```python
def small_model(q):            # pretend SLM: returns answer + confidence
    easy = {"reset password": ("Use Settings > Security > Reset.", 0.95)}
    return easy.get(q, ("not sure", 0.3))

def large_model(q): return f"(large model) detailed answer to: {q}"

def cascade(q, threshold=0.8):
    ans, conf = small_model(q)
    return ("small", ans) if conf >= threshold else ("large", large_model(q))

for q in ["reset password", "compare our Q3 churn drivers across regions"]:
    print(cascade(q))
```

## Pitfalls
- Expecting broad world knowledge or long multi-step reasoning from a 1B model.
- Skipping evaluation of the escalation threshold.

## Check yourself
??? question "What is distillation?"
    Training a small model to imitate a larger model's outputs or distributions.

??? question "Why use a cascade?"
    Cheap, fast handling of easy requests while preserving quality on hard ones.

## Related
[[17]] · [[14]] · [[ai-agents:11]]

# 19 · Reasoning Models

## In one line
Reasoning models are LLMs trained (often with reinforcement learning on
verifiable problems) to **think at length before answering** — producing a
long internal chain of thought — trading more tokens and time for better
results on hard maths, coding and planning.

## Why it matters
They changed how capability scales: besides bigger training runs, you can
spend more **test-time compute** per question. They excel at multi-step
problems but are slower and costlier, and overkill for simple tasks.

## How it works
- **Training:** RL with rewards from checkable outcomes (correct maths
  answers, passing tests), which encourages useful strategies: decomposing,
  checking work, backtracking.
- **Inference:** the model emits reasoning tokens (sometimes hidden or
  summarised by the API) before the final answer.
- **Controls:** many APIs expose a reasoning effort or thinking budget; more
  budget generally means better accuracy on hard problems, with diminishing
  returns.
- **Prompting differs:** give the goal and constraints clearly; you usually
  don't need "think step by step" — they already do.

## Try it
Test-time compute in miniature: more "thinking" (search) solves more.

```python
import itertools

def solve(target, numbers, budget):
    """Find an expression with + and * over numbers that hits target, trying at most `budget` candidates."""
    tried = 0
    for ops in itertools.product("+*", repeat=len(numbers) - 1):
        expr = str(numbers[0]) + "".join(o + str(n) for o, n in zip(ops, numbers[1:]))
        tried += 1
        if eval(expr) == target:
            return expr, tried
        if tried >= budget:
            break
    return None, tried

for budget in (2, 8, 32):
    print(budget, solve(target=27, numbers=[2, 3, 4, 5, 1], budget=budget))
```

## Pitfalls
- Using a reasoning model for simple extraction — slower and pricier for no gain.
- Over-prescriptive step-by-step prompts that fight the model's own strategy.

## Check yourself
??? question "What kind of rewards drive reasoning-model training?"
    Verifiable outcomes such as correct maths answers or passing tests.

??? question "What is test-time compute?"
    Spending more computation (tokens) at inference time to improve answers.

## Related
[[prompt-engineering:07]] · [[09]] · [[16]]

# 20 · Benchmarks and Evals

## In one line
Benchmarks measure general LLM abilities on standard test sets; evals measure
*your* model + prompt + system on *your* task — and both need care about
contamination, statistics and what is really being measured.

## Why it matters
Model announcements cite benchmark wins; your users care about your task.
Reading benchmarks critically and running your own evals stops costly model
choices made on hype.

## How it works
Benchmark families: knowledge (MMLU-Pro), expert reasoning (GPQA Diamond,
Humanity's Last Exam), maths (GSM8K — saturated; MATH, AIME), coding
(HumanEval — saturated; LiveCodeBench, SWE-bench Verified), long context
(RULER), instruction following (IFEval), human preference arenas.

Reading them well:

- **Contamination:** test items leaked into training inflate scores; prefer
  fresh or held-out benchmarks.
- **Saturation:** when every model scores 95%+, differences are noise.
- **Setup matters:** prompts, few-shot count, tools and sampling change scores.
- **Uncertainty:** with N items, a score has a confidence interval — small N
  means wide intervals.

## Try it
Is model B really better than model A? A Wilson confidence interval on each
pass rate:

```python
import math

def wilson(passed, n, z=1.96):
    p = passed / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(centre - half, 3), round(centre + half, 3)

for name, passed, n in [("model A", 41, 50), ("model B", 45, 50), ("model B, 500 items", 450, 500)]:
    print(f"{name:>20}: {passed}/{n} -> 95% CI {wilson(passed, n)}")
```

With 50 items the intervals overlap heavily: 82% vs 90% is not convincing
evidence. Compare models on the **same** items and count flips for a sharper
test.

## Pitfalls
- Choosing by a single benchmark number with no uncertainty.
- Evals built from easy, synthetic cases instead of real traffic.

## Check yourself
??? question "Why can't you trust 82% vs 90% on 50 items as a real difference?"
    The confidence intervals overlap a lot; the gap could be noise.

??? question "What is benchmark contamination?"
    Test items appearing in training data, inflating scores.

## Related
[[generative-ai:19]] · [[rag:20]] · [[ai-agents:19]]
