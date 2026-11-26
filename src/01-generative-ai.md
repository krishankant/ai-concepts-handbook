---
title: Generative AI
slug: generative-ai
blurb: What generative models are, how they are built and trained, the model families behind text, image, audio and video, and how to judge and deploy them responsibly.
---
Generative AI is the umbrella: models that **create** new content — text,
images, audio, code, video — instead of only labelling existing content. This
track gives you the map. Several concepts here (transformers, tokens,
temperature) get a deeper, more mechanical treatment in the
[LLMs track](../llms/index.md); here the goal is to see how the pieces fit.

```mermaid
flowchart LR
  D[Huge unlabeled data] --> P[Pre-training]
  P --> F[Foundation model]
  F --> T[Fine-tuning / RLHF]
  T --> A[Assistant you prompt]
  A --> O[Generated text, image, audio, video]
```

# 01 · What is Generative AI

## In one line
Generative AI is software that has learned the patterns of a kind of data so
well that it can produce **new** examples of that data on request.

## Why it matters
Before 2020, most production ML answered narrow questions: *is this email
spam? what will this house sell for?* Generative models answer open-ended
requests: *write the email, draw the house, summarise the contract.* That shift
turned ML from a feature inside a product into something people talk to
directly.

## How it works
Every generative model learns a probability distribution over its data and
then **samples** from it.

- A **language model** learns `P(next token | previous tokens)`. Generate by
  repeatedly sampling one token and appending it ([[llms:06]]).
- An **image diffusion model** learns how to remove noise from a picture.
  Generate by starting from pure noise and denoising step by step ([[14]]).
- A **GAN** learns a generator that turns random numbers into images good
  enough to fool a critic ([[15]]).

The same recipe repeats: *collect lots of data → train a model to predict or
reconstruct it → sample from the model, steering it with a prompt.*

## Try it
The tiniest generative model: a character-level bigram model. It "learns"
which letter tends to follow which, then generates new words.

```python
import random
from collections import defaultdict

names = ["anna", "arjun", "aditi", "maria", "mohan", "nina", "rohan", "riya", "sara", "samir"]
counts = defaultdict(lambda: defaultdict(int))
for name in names:
    padded = "^" + name + "$"           # ^ = start, $ = end
    for a, b in zip(padded, padded[1:]):
        counts[a][b] += 1                # learn: how often does b follow a?

def generate(rng):
    out, ch = "", "^"
    while True:
        nxt = counts[ch]
        ch = rng.choices(list(nxt), weights=nxt.values())[0]   # sample, don't pick the max
        if ch == "$" or len(out) > 10:
            return out
        out += ch

rng = random.Random(0)
print([generate(rng) for _ in range(6)])   # new, name-like strings
```

Scale "letters" up to tokens, "counts" up to a 100-billion-parameter neural
network, and "10 names" up to most of the public internet, and you have the
core idea of an LLM.

## Pitfalls
- **Treating output as retrieved fact.** It is *sampled*, so it can be fluent
  and wrong ([[13]]).
- **Assuming one model does everything.** Text, image and audio models are
  different families with different strengths ([[17]]).

## Check yourself
??? question "Why does the bigram model sample instead of always picking the most likely next letter?"
    Always picking the maximum gives the same output every time and loops on
    the most common pattern. Sampling is what produces variety — the same
    reason LLMs have a temperature setting ([[11]]).

??? question "What does a generative model actually learn?"
    A probability distribution over the data (or a way to transform noise into
    data). Generation is sampling from it.

## Related
[[02]] · [[08]] · [[llms:01]]

# 02 · Generative vs Discrim.

## In one line
A **discriminative** model learns to tell classes apart, `P(label | input)`; a
**generative** model learns what the data itself looks like, `P(input)` or
`P(input | label)`, so it can produce more of it.

## Why it matters
It tells you which tool fits the job. Fraud detection, spam filters and
ranking are discriminative problems — a small, cheap classifier often beats a
giant LLM there. Writing, drafting, translating and summarising are
generative.

## How it works

| | Discriminative | Generative |
|---|---|---|
| Learns | the boundary between classes | the shape of the data |
| Output | a label or a score | new samples (and, often, likelihoods) |
| Examples | logistic regression, BERT classifiers, gradient-boosted trees | GPT-style LLMs, diffusion, GANs, VAEs, Naive Bayes |
| Data need | labelled examples | mostly unlabelled data |

An LLM can *act* as a classifier ("Is this review positive? Answer yes/no"),
but it does so by generating the word "yes" — it is a generative model used
discriminatively.

## Try it
Naive Bayes is a classic **generative** classifier: it models what each class's
text looks like, then uses Bayes' rule to classify.

```python
from collections import Counter
import math

train = [("win money now", "spam"), ("cheap money offer", "spam"),
         ("meeting at noon", "ham"), ("see you at lunch", "ham")]
words = {c: Counter() for c in ("spam", "ham")}
for text, label in train:
    words[label].update(text.split())
vocab = {w for c in words for w in words[c]}

def log_p_text_given(label, text):          # the generative part: P(text | class)
    total = sum(words[label].values())
    return sum(math.log((words[label][w] + 1) / (total + len(vocab))) for w in text.split())

def classify(text):                         # Bayes' rule turns it into a classifier
    return max(("spam", "ham"), key=lambda c: log_p_text_given(c, text) + math.log(0.5))

print(classify("cheap money"), classify("lunch at noon"))
```

## Pitfalls
- Using a 70B-parameter generative model for a task a 10 MB classifier solves
  faster, cheaper and more reproducibly.
- Forgetting that generative models can be *evaluated* like classifiers when
  you constrain the output (see [[prompt-engineering:10]]).

## Check yourself
??? question "Is an LLM answering 'positive' or 'negative' a discriminative model?"
    No — it is a generative model used for a discriminative task. It produces
    the label by generating tokens.

??? question "Which family usually needs labelled data?"
    Discriminative models. Generative pre-training mostly uses unlabelled data.

## Related
[[01]] · [[03]] · [[19]]

# 03 · Neural Networks

## In one line
A neural network is a stack of simple functions — multiply by weights, add a
bias, apply a non-linearity — whose weights are tuned by gradient descent until
the stack maps inputs to the outputs you want.

## Why it matters
Every modern generative model is a neural network. Knowing what "weights",
"layers", "loss" and "training" mean lets you read model cards, understand why
models need GPUs, and reason about fine-tuning.

## How it works
1. **Neuron:** `output = activation(w · x + b)`.
2. **Layer:** many neurons side by side = a matrix multiply plus activation.
3. **Network:** layers stacked; the output of one is the input of the next.
4. **Loss:** a number saying how wrong the output is.
5. **Backpropagation:** compute how the loss changes with each weight (the
   gradient).
6. **Gradient descent:** nudge every weight a little in the direction that
   lowers the loss. Repeat millions of times.

The non-linearity (ReLU, GELU, …) matters: without it, a stack of layers
collapses into one big linear function and cannot learn curves.

## Try it
A two-layer network learning XOR — the classic problem a single linear layer
cannot solve.

```python
import numpy as np

rng = np.random.default_rng(0)
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
y = np.array([[0], [1], [1], [0]], float)

W1, b1 = rng.normal(size=(2, 8)), np.zeros(8)
W2, b2 = rng.normal(size=(8, 1)), np.zeros(1)
sigmoid = lambda z: 1 / (1 + np.exp(-z))

for step in range(5000):
    h = np.tanh(X @ W1 + b1)            # hidden layer (the non-linearity)
    out = sigmoid(h @ W2 + b2)          # output layer
    # backpropagation for binary cross-entropy loss
    d_out = (out - y) / len(X)
    dW2, db2 = h.T @ d_out, d_out.sum(0)
    d_h = (d_out @ W2.T) * (1 - h ** 2)
    dW1, db1 = X.T @ d_h, d_h.sum(0)
    for p, g in ((W1, dW1), (b1, db1), (W2, dW2), (b2, db2)):
        p -= 1.0 * g                    # gradient descent step

print(out.round(2).ravel())             # close to [0, 1, 1, 0]
```

## Pitfalls
- "More layers = smarter" is not automatic; data, architecture and training
  recipe matter as much as size.
- Weights are not a database. A network stores *patterns*, which is why it can
  generalise — and why it can misremember ([[13]]).

## Check yourself
??? question "What would happen to the XOR network without the tanh?"
    The two layers would compose into a single linear map, which cannot
    separate XOR. Loss would plateau around 0.69.

??? question "What is a 'parameter' in '7B parameters'?"
    One trainable number — a weight or a bias. A 7B model has seven billion of them.

## Related
[[04]] · [[09]] · [[llms:02]]

# 04 · Transformers

## In one line
The transformer is the neural-network architecture behind almost every modern
generative model: it processes a whole sequence at once and lets every
position look at every other position through **attention**.

## Why it matters
Earlier sequence models (RNNs, LSTMs) read one token at a time, which was slow
to train and forgetful over long text. Transformers (Vaswani et al., 2017,
*Attention Is All You Need*) train in parallel on GPUs and handle long-range
dependencies — that is what made scaling to billions of parameters practical.

## How it works
A transformer is a stack of identical **blocks**. Each block has two parts:

```mermaid
flowchart TB
  In[Token embeddings + positions] --> A[Self-attention: mix information across tokens]
  A --> N1[Add & normalise]
  N1 --> M[Feed-forward MLP: process each token]
  M --> N2[Add & normalise]
  N2 --> Out[To next block ... final layer predicts next token]
```

1. **Self-attention** ([[05]]) lets each token gather information from other
   tokens.
2. **Feed-forward network** transforms each token's vector independently —
   much of the model's "knowledge" lives here.
3. **Residual connections and normalisation** keep training stable when you
   stack dozens of blocks.

Three variants exist: **encoder-only** (BERT — great for classification and
embeddings), **decoder-only** (GPT, Claude, Llama — generation) and
**encoder-decoder** (T5, original translation models). Generative chat models
are almost all decoder-only.

## Try it
The full mechanics with runnable code are in [[llms:02]] and [[llms:03]]. The
shape-level intuition:

```python
import numpy as np

seq_len, d_model, n_blocks = 6, 16, 4
x = np.random.default_rng(0).normal(size=(seq_len, d_model))  # one vector per token
for _ in range(n_blocks):
    # every block keeps the shape (seq_len, d_model) — it refines each token's vector
    x = x + 0.1 * np.tanh(x @ np.eye(d_model))   # stand-in for attention + MLP
print(x.shape)   # (6, 16): same shape in and out, which is why blocks stack
```

## Pitfalls
- Thinking attention alone is the model. Most parameters sit in the
  feed-forward layers.
- Ignoring cost: attention compares every token with every other, so compute
  grows roughly with the square of sequence length ([[12]]).

## Check yourself
??? question "Why could transformers scale where RNNs struggled?"
    They process all positions in parallel during training (good GPU
    utilisation) and connect distant tokens directly through attention.

??? question "Which variant would you pick to build sentence embeddings?"
    Encoder-only (BERT-style) models are the usual choice.

## Related
[[05]] · [[llms:02]] · [[llms:05]]

# 05 · Self-Attention

## In one line
Self-attention lets each token build its new representation as a **weighted
average of every token's information**, where the weights say how relevant
each other token is.

## Why it matters
It is how a model knows that in *"The animal didn't cross the street because
it was tired"*, **it** refers to *animal*. Every capability that needs context
— coreference, following instructions, using a retrieved document — runs
through attention.

## How it works
For each token the model computes three vectors:

- **Query (Q):** what am I looking for?
- **Key (K):** what do I contain?
- **Value (V):** what do I pass on if selected?

Then `Attention(Q, K, V) = softmax(Q·Kᵀ / √d) · V`. The dot product of a
query with every key gives relevance scores; softmax turns them into weights
that sum to 1; the output is the weighted mix of values. **Multi-head**
attention runs several of these in parallel so different heads can track
different relationships (syntax, coreference, position).

## Try it

```python
import numpy as np

tokens = ["the", "cat", "sat"]
rng = np.random.default_rng(1)
X = rng.normal(size=(3, 4))                         # token vectors
Wq, Wk, Wv = (rng.normal(size=(4, 4)) for _ in range(3))
Q, K, V = X @ Wq, X @ Wk, X @ Wv

scores = Q @ K.T / np.sqrt(4)
weights = np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)  # softmax per row
out = weights @ V

for t, row in zip(tokens, weights):
    print(t, "attends to", dict(zip(tokens, row.round(2).tolist())))
print(out.shape)  # (3, 4): one new vector per token
```

Each row of `weights` sums to 1 — it is literally "how much this token listens
to each other token".

## Pitfalls
- Reading attention weights as an explanation of the model's reasoning. They
  are one signal among many and can mislead.
- Forgetting the **causal mask** in generation models: a token may only attend
  to earlier tokens, otherwise it would see the answer ([[llms:03]]).

## Check yourself
??? question "Why divide by √d?"
    Dot products grow with vector dimension; without scaling, softmax saturates
    and gradients vanish.

??? question "What does a row of the weights matrix sum to?"
    1 — it is a probability distribution over the tokens being attended to.

## Related
[[04]] · [[llms:03]] · [[12]]

# 06 · Tokens and Tokenization

## In one line
Models do not read characters or words; they read **tokens** — chunks of text
(often word pieces) mapped to integer IDs by a tokenizer.

## Why it matters
Tokens are the unit of **price, speed and limits**. Context windows, rate
limits and API bills are all counted in tokens. Tokenization also explains odd
behaviours: models miscounting letters in "strawberry", or doing worse in
languages that need more tokens per word.

## How it works
1. Text is split into pieces from a fixed vocabulary (typically 30k–200k
   entries) learned from data, usually with Byte-Pair Encoding ([[llms:04]]).
2. Each piece maps to an integer ID.
3. Each ID maps to an embedding vector ([[07]]) — that is what the network sees.

Rules of thumb for English: **1 token ≈ 4 characters ≈ ¾ of a word**; 1,000
tokens ≈ 750 words. Code, numbers and non-Latin scripts usually use more
tokens per character.

## Try it
A toy greedy tokenizer over a tiny vocabulary — real tokenizers work the same
way with a learned vocabulary.

```python
vocab = ["un", "believ", "able", "token", "ization", "s", " ", "a", "b", "e", "l", "i", "v", "t", "o", "k", "n", "z", "u"]
ids = {piece: i for i, piece in enumerate(vocab)}

def tokenize(text):
    out, i = [], 0
    while i < len(text):
        # take the longest vocabulary piece that matches here
        piece = max((p for p in vocab if text.startswith(p, i)), key=len)
        out.append(piece)
        i += len(piece)
    return out

pieces = tokenize("unbelievable tokenizations")
print(pieces)
print([ids[p] for p in pieces])
```

To count real tokens for a given model, use that provider's tokenizer or
token-counting API — counts differ between model families.

## Pitfalls
- Estimating cost in words instead of tokens.
- Asking a model to count characters or reverse strings and being surprised:
  it never saw the individual letters.
- Assuming the same text costs the same tokens across providers.

## Check yourself
??? question "Roughly how many tokens is a 3,000-word English report?"
    About 4,000 tokens (3,000 ÷ 0.75).

??? question "Why do models struggle to count letters in a word?"
    The word arrives as one or a few token IDs, not as letters.

## Related
[[07]] · [[llms:04]] · [[12]]

# 07 · Embeddings

## In one line
An embedding is a list of numbers (a vector) that represents the **meaning** of
a token, sentence, image or document, so that similar things end up close
together.

## Why it matters
Embeddings power semantic search, RAG, recommendations, clustering and
deduplication. Inside an LLM, every token becomes an embedding before anything
else happens.

## How it works
- **Token embeddings** are a learned lookup table: token ID → vector. They are
  the model's first layer.
- **Sentence/document embeddings** come from a dedicated embedding model that
  squeezes a whole passage into one vector (e.g. 384–3072 numbers).
- Closeness is measured with **cosine similarity** ([[vector-databases:04]]):
  1 means same direction, 0 unrelated.

Famous property from word2vec: directions carry meaning —
`king − man + woman ≈ queen`.

## Try it
Hand-made 3-D "embeddings" (dimensions: royalty, gender, food) show the idea.

```python
import numpy as np

emb = {
    "king":  np.array([0.9,  0.8, 0.0]),
    "queen": np.array([0.9, -0.8, 0.0]),
    "man":   np.array([0.1,  0.8, 0.0]),
    "woman": np.array([0.1, -0.8, 0.0]),
    "pizza": np.array([0.0,  0.0, 0.9]),
}
cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

target = emb["king"] - emb["man"] + emb["woman"]
print(max(emb, key=lambda w: cos(emb[w], target)))      # queen
print(round(cos(emb["king"], emb["queen"]), 2), round(cos(emb["king"], emb["pizza"]), 2))
```

Real embedding models learn hundreds of dimensions that are not human-readable,
but the geometry works the same way.

## Pitfalls
- Comparing vectors from **different** embedding models — the spaces are
  incompatible.
- Expecting embeddings to capture exact facts like numbers, negation or IDs;
  that is why RAG often adds keyword search ([[rag:10]]).

## Check yourself
??? question "Can you search embeddings from model A with a query embedded by model B?"
    No. Each model has its own coordinate system; re-embed everything with one model.

??? question "What does cosine similarity of ~0 suggest?"
    The two items are unrelated in the model's view.

## Related
[[vector-databases:02]] · [[rag:05]] · [[06]]

# 08 · Foundation Models

## In one line
A foundation model is a large model pre-trained on broad data that can be
adapted to many tasks — through prompting, fine-tuning or tools — instead of
being trained for one task.

## Why it matters
It changed the economics of AI. You no longer train a model per task; you pick
a foundation model (GPT, Claude, Gemini, Llama, Mistral, Qwen…) and adapt it.
Your engineering effort shifts to **prompts, data, retrieval, evaluation and
integration**.

## How it works
```mermaid
flowchart LR
  A[Pre-training on trillions of tokens] --> B[Base model: autocompletes text]
  B --> C[Instruction tuning + RLHF]
  C --> D[Chat / assistant model]
  D --> E1[Prompting]
  D --> E2[RAG]
  D --> E3[Fine-tuning]
  D --> E4[Agents + tools]
```

Ways to adapt, from cheapest to most involved:

1. **Prompting** — instructions and examples ([[prompt-engineering:01]]).
2. **RAG** — give it your documents at query time ([[rag:01]]).
3. **Tools / agents** — let it call APIs ([[ai-agents:04]]).
4. **Fine-tuning** — change weights with your examples ([[09]]).

Choose by asking: is the gap **knowledge** (use RAG), **behaviour/format**
(prompt, then fine-tune), or **action** (tools)?

## Try it
A decision helper you can adapt to your own projects:

```python
def adaptation_strategy(needs_private_knowledge, knowledge_changes_often,
                        needs_custom_style, has_1k_plus_examples, needs_actions):
    plan = ["start with a strong prompt + an eval set"]
    if needs_private_knowledge:
        plan.append("add RAG" + (" (re-index on change)" if knowledge_changes_often else ""))
    if needs_actions:
        plan.append("add tool calling / an agent loop")
    if needs_custom_style and has_1k_plus_examples:
        plan.append("consider fine-tuning (LoRA) once prompting plateaus")
    return plan

print(adaptation_strategy(True, True, False, False, True))
```

## Pitfalls
- Fine-tuning to add knowledge that changes weekly — RAG is cheaper and stays
  current.
- Picking a model by leaderboard rank instead of on **your** eval set ([[19]]).

## Check yourself
??? question "Your support bot must answer from a policy doc updated monthly. Fine-tune or RAG?"
    RAG. The knowledge changes, and you want citations to the current doc.

??? question "What is a 'base model'?"
    A pre-trained model before instruction tuning: it continues text but does
    not reliably follow instructions.

## Related
[[09]] · [[llms:17]] · [[llms:08]]

# 09 · Pre-training & Fine-tune

## In one line
**Pre-training** teaches a model general patterns from a huge unlabelled corpus;
**fine-tuning** continues training on a small, targeted dataset to shape it for
a specific behaviour or domain.

## Why it matters
Pre-training costs millions of dollars and is done by a few labs. Fine-tuning
can cost tens of dollars and is something you might do. Knowing the difference
tells you what is realistic for your team.

## How it works

| | Pre-training | Fine-tuning |
|---|---|---|
| Data | trillions of tokens, mostly web/books/code | hundreds to tens of thousands of curated examples |
| Objective | predict the next token | predict *your* target outputs |
| Cost | weeks on thousands of GPUs | minutes–hours on one or a few GPUs |
| Result | base model with broad knowledge | specialised behaviour, format, tone |

Fine-tuning flavours:

- **Supervised fine-tuning (SFT):** input → ideal output pairs.
- **Preference tuning (RLHF, DPO):** pairs of better/worse answers ([[18]]).
- **Parameter-efficient (LoRA):** train small adapter matrices instead of all
  weights ([[llms:13]]).

## Try it
What an SFT dataset looks like — usually JSONL in a chat format:

```python
import json

examples = [
    {"messages": [
        {"role": "system", "content": "You write release notes in 3 bullet points."},
        {"role": "user", "content": "Changes: fixed login bug; added dark mode; faster search"},
        {"role": "assistant", "content": "- Fixed a bug that blocked some logins\n- New: dark mode\n- Search is now faster"},
    ]},
]
jsonl = "\n".join(json.dumps(e) for e in examples)
print(jsonl[:120], "...")
# Quality check worth automating: every example ends with the assistant turn you want learned
assert all(e["messages"][-1]["role"] == "assistant" for e in examples)
```

## Pitfalls
- **Catastrophic forgetting:** aggressive fine-tuning can erode general skills.
- **Garbage in:** 500 clean examples beat 50,000 noisy ones.
- Fine-tuning before you have an evaluation set — you cannot tell if it helped.

## Check yourself
??? question "Which stage gives the model its world knowledge?"
    Pre-training. Fine-tuning mostly shapes behaviour and format.

??? question "Why is LoRA popular?"
    It trains a tiny fraction of parameters, so it is cheap, fast and the
    adapters are small files you can swap.

## Related
[[llms:07]] · [[llms:13]] · [[18]]

# 10 · Prompts and Completions

## In one line
A **prompt** is the input you give a generative model; the **completion** is
what it generates in response — and the model's whole job is to produce the
most plausible continuation of that prompt.

## Why it matters
With foundation models, the prompt is the program. Most quality problems
("too vague", "wrong format", "made something up") are fixed first by changing
the prompt, long before anyone touches model weights.

## How it works
Chat APIs structure the prompt as messages:

- **system** — standing instructions, persona, rules ([[prompt-engineering:03]])
- **user** — the request
- **assistant** — previous model replies (for multi-turn context)

Under the hood these are flattened into one token sequence with special
markers, and the model generates the next tokens until it emits a stop token
or hits `max_tokens`.

A base model only *continues* text, so prompts were written as documents to
complete ("Q: … A:"). Chat models are tuned to follow instructions, so you can
just ask.

## Try it
How a chat request is shaped (provider-neutral):

```python
def build_request(system, history, user_msg, max_tokens=300):
    return {
        "system": system,
        "messages": history + [{"role": "user", "content": user_msg}],
        "max_tokens": max_tokens,   # hard cap on the completion length
    }

req = build_request(
    system="You are a concise assistant. Answer in at most two sentences.",
    history=[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello! How can I help?"}],
    user_msg="What is a completion?",
)
print(len(req["messages"]), "messages; last:", req["messages"][-1])
```

## Pitfalls
- Hoping the model infers unstated requirements (audience, length, format).
- Forgetting that the whole conversation history is re-sent and billed every
  turn ([[12]]).
- Setting `max_tokens` too low and getting truncated JSON.

## Check yourself
??? question "Why do long chats get slower and more expensive?"
    Every turn sends the entire history as input tokens.

??? question "What stops a completion?"
    A stop token/sequence, the `max_tokens` limit, or (with tools) a tool call.

## Related
[[prompt-engineering:01]] · [[11]] · [[12]]

# 11 · Temperature & Top-p

## In one line
**Temperature** and **top-p** control how adventurous the model is when it
picks each next token: low = predictable, high = varied.

## Why it matters
The same prompt can give a crisp extraction or a creative brainstorm depending
on these two knobs. Wrong settings cause flaky JSON, repetitive copy or
nonsense.

## How it works
At every step the model outputs a probability for every token in the
vocabulary.

- **Temperature** `T` divides the raw scores (logits) before softmax.
  `T < 1` sharpens the distribution (favourite token wins more); `T > 1`
  flattens it. `T → 0` approaches always choosing the top token (greedy).
- **Top-p (nucleus)** keeps only the smallest set of tokens whose
  probabilities add up to `p` (e.g. 0.9) and samples from those — it cuts off
  the long tail of unlikely tokens.

Typical settings: extraction, classification, code → low temperature (0–0.3);
general chat → default (~0.7–1.0); brainstorming → higher.

## Try it

```python
import numpy as np

tokens = ["blue", "clear", "grey", "falling", "purple"]
logits = np.array([3.0, 2.5, 1.5, 0.2, -1.0])     # "The sky is ..."

def probs(T):
    z = np.exp(logits / T)
    return z / z.sum()

for T in (0.2, 1.0, 2.0):
    print(f"T={T}:", dict(zip(tokens, probs(T).round(2).tolist())))

def top_p_filter(p, cutoff=0.9):
    order = np.argsort(p)[::-1]
    keep = order[: np.searchsorted(np.cumsum(p[order]), cutoff) + 1]
    return [tokens[i] for i in keep]

print("top-p 0.9 keeps:", top_p_filter(probs(1.0)))
```

Watch the probability of "blue" swing from ~90% at `T=0.2` to much flatter at
`T=2.0`.

## Pitfalls
- Tuning temperature *and* top-p aggressively together — change one at a time.
- Expecting `temperature=0` to be perfectly deterministic; batching and
  hardware can still cause small differences.
- Some newer reasoning models fix or ignore these settings — check the docs.

## Check yourself
??? question "You need the same JSON fields every time. High or low temperature?"
    Low — plus structured output features where available.

??? question "What does top-p = 0.1 do?"
    Keeps only the few most likely tokens that together make up 10% of the
    probability mass — very conservative sampling.

## Related
[[llms:11]] · [[prompt-engineering:16]] · [[13]]

# 12 · Context Window

## In one line
The context window is the maximum number of tokens a model can consider at
once — prompt, documents, conversation history **and** the answer it writes.

## Why it matters
It caps how much you can stuff in: a long contract, a codebase, a chat
history. It also drives cost and latency — every token in the window is paid
for and processed.

## How it works
- Windows range from ~8k tokens in small models to hundreds of thousands or
  around a million in frontier models.
- `input tokens + output tokens ≤ context window` (output usually also has its
  own smaller cap).
- Bigger is not free: attention cost grows with length, and models are often
  worse at using information buried in the **middle** of a very long context
  ("lost in the middle").

## Try it
A budget check you can run before sending a request:

```python
def fits(context_window, system_tokens, history_tokens, doc_tokens, max_output):
    used = system_tokens + history_tokens + doc_tokens + max_output
    return used <= context_window, context_window - used

ok, spare = fits(context_window=128_000, system_tokens=800,
                 history_tokens=6_000, doc_tokens=110_000, max_output=4_000)
print(ok, spare)   # True, 7200 tokens of headroom
```

## Pitfalls
- Pasting everything "because it fits" — relevance beats volume. Retrieve the
  right pieces instead ([[rag:15]]).
- Forgetting the conversation grows each turn until it overflows; summarise or
  trim old turns ([[ai-agents:06]]).

## Check yourself
??? question "Does max_tokens for the answer count against the window?"
    Yes. Input plus output must fit.

??? question "Why might a model miss a fact on page 40 of an 80-page prompt?"
    Recall tends to be weaker for information in the middle of long contexts.

## Related
[[llms:10]] · [[rag:15]] · [[prompt-engineering:20]]

# 13 · Hallucinations

## In one line
A hallucination is a fluent, confident output that is false or unsupported —
an invented citation, API, statistic or fact.

## Why it matters
It is the number-one trust problem in generative AI. In legal, medical,
financial or customer-facing settings a confident wrong answer is worse than
"I don't know".

## How it works
The model is trained to produce *plausible* text, not to check facts. When the
answer is not well represented in training data — or the question presupposes
something false — the most plausible-sounding continuation can be made up.
Common triggers:

- niche facts, recent events, exact numbers, IDs, quotes and URLs;
- prompts that pressure an answer ("list 10 studies proving…");
- long contexts where the relevant evidence is missed.

Mitigations, in order of impact:

1. **Grounding** — give the source material (RAG) and require answers from it
   ([[rag:16]]).
2. **Permission to abstain** — "If the answer is not in the documents, say you
   don't know."
3. **Citations** you can verify programmatically.
4. **Tools** for things models are bad at (calculators, search, databases).
5. **Evals** that measure hallucination rate on your data ([[19]]).

## Try it
A cheap grounding check: flag answer sentences whose content words barely
appear in the source.

```python
import re

source = "Our refund window is 30 days. Refunds go to the original payment method."
answer = "Refunds are allowed within 30 days. We also offer free lifetime repairs."

def unsupported(answer, source, threshold=0.5):
    src = set(re.findall(r"[a-z]+", source.lower()))
    flagged = []
    for sent in re.split(r"(?<=\.)\s+", answer):
        words = [w for w in re.findall(r"[a-z]+", sent.lower()) if len(w) > 3]
        overlap = sum(w in src for w in words) / max(len(words), 1)
        if overlap < threshold:
            flagged.append(sent)
    return flagged

print(unsupported(answer, source))   # flags the invented repairs claim
```

Real systems use an LLM judge or an entailment model for this, but the
principle — check each claim against the source — is the same.

## Pitfalls
- Believing a bigger model "fixes" hallucination; it reduces it, never removes it.
- Asking the model whether it hallucinated, without giving it the source to check against.

## Check yourself
??? question "Which is most likely to be hallucinated: a summary of a pasted article, or a DOI for a paper?"
    The DOI — exact identifiers from memory are a classic hallucination.

??? question "What single prompt change reduces hallucination in RAG?"
    Explicitly allowing and instructing "say you don't know" when the context lacks the answer.

## Related
[[llms:12]] · [[rag:16]] · [[19]]

# 14 · Diffusion Models

## In one line
A diffusion model generates images (or audio/video) by starting from pure noise
and **removing noise step by step**, guided by a text prompt, until a clean
sample appears.

## Why it matters
Diffusion is behind most modern image and video generators (Stable Diffusion,
Imagen, DALL·E 3, Midjourney-style systems, and many video models). It
produces high-quality, diverse images and is easy to steer with text.

## How it works
1. **Forward process (training data prep):** take a real image and add a bit
   of Gaussian noise, many times, until it is pure static.
2. **Training:** a network (U-Net or transformer) learns to predict the noise
   that was added at each step.
3. **Generation:** start from random noise; repeatedly subtract the predicted
   noise. Each step makes the image a little cleaner.
4. **Conditioning:** a text encoder embeds the prompt; the denoiser uses it
   (via cross-attention) so the image matches the text.
   **Classifier-free guidance** strengthens how closely it follows the prompt.
5. **Latent diffusion:** do all of this in a compressed latent space (from a
   VAE, [[15]]) instead of raw pixels — far cheaper.

## Try it
A 1-D toy: the "data" is the number 5. We add noise, and a perfect denoiser
walks a random start back towards the data.

```python
import numpy as np

rng = np.random.default_rng(0)
steps, target = 50, 5.0
betas = np.linspace(1e-3, 0.2, steps)
alpha_bar = np.cumprod(1 - betas)

x = rng.normal()                                   # start from pure noise
for t in reversed(range(steps)):
    # an ideal model's noise prediction, given that the data is `target`
    eps_hat = (x - np.sqrt(alpha_bar[t]) * target) / np.sqrt(1 - alpha_bar[t])
    x = (x - betas[t] / np.sqrt(1 - alpha_bar[t]) * eps_hat) / np.sqrt(1 - betas[t])
    if t > 0:
        x += np.sqrt(betas[t]) * rng.normal() * 0.1   # a little fresh noise each step
print(round(float(x), 2))   # ends near 5.0
```

A real model has to *learn* `eps_hat` from millions of images; that learned
denoiser is the whole trick.

## Pitfalls
- More steps is not always better; schedulers trade steps for quality.
- Diffusion models struggle with exact text in images, counting and precise
  layouts — check outputs.

## Check yourself
??? question "What does the network actually predict during training?"
    The noise that was added to the image at a given step.

??? question "Why run diffusion in a latent space?"
    Latents are much smaller than pixels, so training and sampling are far cheaper.

## Related
[[15]] · [[16]] · [[17]]

# 15 · GANs and VAEs

## In one line
**GANs** pit a generator against a discriminator until fakes look real;
**VAEs** learn to compress data into a smooth latent space and decode samples
from it.

## Why it matters
They were the dominant image generators before diffusion and are still used:
GANs for fast, sharp, real-time generation (super-resolution, face filters);
VAEs as the compression stage inside latent diffusion models.

## How it works
**GAN (Generative Adversarial Network)**

- *Generator* turns random noise into a fake sample.
- *Discriminator* tries to tell real from fake.
- They train against each other; the generator improves until the
  discriminator cannot tell.
- Strength: one forward pass per image, very fast. Weakness: unstable
  training and **mode collapse** (producing only a few kinds of output).

**VAE (Variational Autoencoder)**

- *Encoder* maps input to a distribution (mean, variance) in latent space.
- *Decoder* reconstructs the input from a sample of that distribution.
- Loss = reconstruction error + a KL term that keeps the latent space smooth,
  so random latent points decode to plausible data.
- Strength: stable, meaningful latent space. Weakness: outputs on their own
  tend to be blurry.

```mermaid
flowchart LR
  subgraph GAN
    Z[noise] --> G[Generator] --> F[fake]
    F --> D[Discriminator]
    R[real] --> D --> RF[real or fake?]
  end
  subgraph VAE
    X[image] --> E[Encoder] --> L[latent z] --> Dec[Decoder] --> X2[reconstruction]
  end
```

## Try it
The VAE's key move, the **reparameterisation trick**, makes sampling
differentiable:

```python
import numpy as np

rng = np.random.default_rng(0)
mu, log_var = np.array([0.5, -1.0]), np.array([-2.0, -1.0])   # encoder outputs
eps = rng.normal(size=2)
z = mu + np.exp(0.5 * log_var) * eps        # sample = mean + std * noise
kl = -0.5 * np.sum(1 + log_var - mu**2 - np.exp(log_var))   # keeps latents near N(0, 1)
print(z.round(3), round(float(kl), 3))
```

## Pitfalls
- Calling every image generator a GAN — most current ones are diffusion.
- Ignoring mode collapse when evaluating a GAN: check diversity, not just quality.

## Check yourself
??? question "Which is faster at generation time: a GAN or a diffusion model?"
    Usually the GAN — one forward pass versus many denoising steps.

??? question "Where does a VAE appear in Stable Diffusion?"
    It encodes images to latents and decodes latents back to pixels.

## Related
[[14]] · [[02]] · [[17]]

# 16 · Multimodal Models

## In one line
A multimodal model takes in (and sometimes produces) more than one kind of
data — text plus images, audio, video or documents — in a single model.

## Why it matters
Real tasks are multimodal: read a screenshot, describe a chart, answer about a
PDF with tables, transcribe and summarise a meeting. One model that sees and
reads beats a brittle pipeline of OCR + text model.

## How it works
The common recipe for vision-language models:

1. A **vision encoder** (often a ViT) turns an image into a set of patch
   embeddings.
2. A **projector** maps those into the LLM's token-embedding space.
3. The LLM treats them as extra "tokens" alongside the text and attends over
   both.

Audio works similarly with an audio encoder. Models that also *output* images
or speech add a decoder (diffusion, or a speech codec). CLIP-style models train
text and image encoders together so matching pairs land close in a shared
embedding space — the basis of image search.

## Try it
Shared embedding space: rank images for a text query by cosine similarity
(made-up 4-D vectors).

```python
import numpy as np

images = {"dog_on_beach.jpg": [0.9, 0.1, 0.8, 0.0],
          "invoice.png":      [0.0, 0.9, 0.0, 0.7],
          "cat_sofa.jpg":     [0.7, 0.0, 0.1, 0.1]}
query = np.array([0.8, 0.0, 0.9, 0.0])            # "a dog at the seaside"
cos = lambda a, b: a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
ranked = sorted(images, key=lambda k: -cos(np.array(images[k]), query))
print(ranked)
```

## Pitfalls
- Images cost tokens too — often hundreds to thousands per image depending on
  resolution.
- Vision models can misread small text, dense tables and exact counts; verify.
- Images can carry hidden instructions (prompt injection via screenshots).

## Check yourself
??? question "How does an LLM 'see' an image?"
    A vision encoder converts it into embeddings the LLM treats like tokens.

??? question "What does CLIP's shared space enable?"
    Searching images with text (and vice versa) by vector similarity.

## Related
[[17]] · [[07]] · [[ai-agents:14]]

# 17 · Text/Image/Audio/Video

## In one line
Each output modality has its own dominant model family, strengths and failure
modes — pick the right one and know what "good" looks like for it.

## Why it matters
Product teams often say "use AI to make X". Whether X is text, an image, a
voice or a video changes cost, latency, quality checks and legal risk.

## How it works

| Modality | Typical architecture | Good at | Watch out for |
|---|---|---|---|
| **Text / code** | decoder-only transformer LLM | writing, reasoning, summarising, code | hallucination, verbosity |
| **Image** | latent diffusion (some autoregressive) | illustrations, product shots, style | text in image, hands, counting |
| **Audio — speech** | TTS: transformer + neural codec; ASR: encoder-decoder (Whisper-style) | natural voices, transcription | names/jargon, voice-cloning misuse |
| **Audio — music** | diffusion or token-based audio models | backing tracks, loops | licensing, structure over long pieces |
| **Video** | diffusion transformers over space-time patches | short clips, motion | consistency across frames, physics, cost |

Cost and latency rise roughly in the order **text < image < audio < video**.

## Try it
A small router that chooses a model family and a QA check per request type:

```python
PLAN = {
    "text":  ("LLM", "fact-check claims; check length/format"),
    "image": ("diffusion", "inspect text, hands, brand rules"),
    "speech": ("TTS", "listen for mispronounced names; check pacing"),
    "video": ("video diffusion", "watch for flicker and identity drift"),
}

def plan(request):
    for kind in PLAN:
        if kind in request.lower():
            return kind, *PLAN[kind]
    return "text", *PLAN["text"]

print(plan("Make a 10s video of a coffee pour"))
print(plan("Generate an image for the blog header"))
```

## Pitfalls
- Using an LLM to "draw" (it writes SVG/code, not pixels) when a diffusion
  model is the right tool — or vice versa for diagrams with exact labels.
- Skipping rights and consent checks for voices and likenesses ([[20]]).

## Check yourself
??? question "Which modality is usually most expensive per second of output?"
    Video.

??? question "Why might a diagram with exact labels be better generated as code (SVG/Mermaid) than as a diffusion image?"
    Diffusion models are unreliable with exact text and layout; code renders it precisely.

## Related
[[14]] · [[16]] · [[20]]

# 18 · RLHF

## In one line
Reinforcement Learning from Human Feedback trains a model to prefer the answers
**humans rate as better**, turning a text predictor into a helpful, harmless
assistant.

## Why it matters
Pre-training makes a model knowledgeable; RLHF (and its successors like DPO)
makes it *useful*: follow instructions, refuse harmful requests, stay polite,
admit uncertainty. It is a big reason chat models feel so different from base
models.

## How it works
```mermaid
flowchart LR
  S[SFT model] --> G[Generate 2+ answers per prompt]
  G --> H[Humans pick the better one]
  H --> RM[Train a reward model on those preferences]
  RM --> PPO[Optimise the model to score high on the reward model]
  PPO --> KL[KL penalty: don't drift too far from SFT model]
```

1. Start from a supervised fine-tuned model.
2. Collect **preference pairs**: which of two answers is better.
3. Train a **reward model** to predict those preferences.
4. Use RL (classically PPO) to make the model produce higher-reward answers,
   with a penalty for drifting too far from the original.

**DPO** (Direct Preference Optimization) skips the separate reward model and
optimises directly on preference pairs — simpler and now very common. **RLAIF /
Constitutional AI** uses AI-generated feedback guided by written principles to
scale the labelling. Details: [[llms:09]].

## Try it
The heart of the reward model: the Bradley–Terry loss, which is small when the
preferred answer scores higher.

```python
import math

def preference_loss(r_chosen, r_rejected):
    return -math.log(1 / (1 + math.exp(-(r_chosen - r_rejected))))

print(round(preference_loss(2.0, 0.5), 3))   # chosen clearly better -> low loss
print(round(preference_loss(0.5, 2.0), 3))   # model disagrees with humans -> high loss
```

## Pitfalls
- **Reward hacking:** the model learns what *looks* good to raters
  (confident, long, flattering) rather than what *is* good — one source of
  sycophancy.
- Preference data reflects the raters' guidelines and biases.

## Check yourself
??? question "What does the reward model learn to predict?"
    Which of two answers a human would prefer.

??? question "What is DPO's main simplification?"
    It optimises directly on preference pairs without training a separate reward model or running RL.

## Related
[[llms:09]] · [[09]] · [[20]]

# 19 · Evals & Benchmarks

## In one line
**Benchmarks** are shared public test sets that compare models; **evals** are
*your* tests that measure whether a model and prompt work for *your* task.

## Why it matters
Leaderboards tell you which models are generally strong. Only your own evals
tell you whether switching models, changing a prompt or adding RAG made your
product better or worse. Without evals, every change is a guess.

## How it works
Popular benchmarks (each measures something narrow): MMLU / MMLU-Pro
(knowledge), GPQA (hard science Q&A), HumanEval / SWE-bench (coding),
GSM8K / MATH / AIME (maths), plus human-preference arenas. Problems:
contamination (test data leaked into training), saturation, and mismatch with
your task.

Building your own eval:

1. Collect 30–200 real inputs, including hard and edge cases.
2. Define pass/fail per case: exact match, a code check, or an LLM-as-judge
   rubric.
3. Run every change against the same set; track the pass rate and *which*
   cases flipped.
4. Grow the set whenever you find a new failure in production.

## Try it

```python
cases = [
    {"input": "2+2", "expected": "4"},
    {"input": "capital of France", "expected": "paris"},
    {"input": "10/4", "expected": "2.5"},
]

def model_v1(q):  # stand-in for a model call
    return {"2+2": "4", "capital of France": "Paris", "10/4": "2"}[q]

def run_eval(model):
    results = [model(c["input"]).strip().lower() == c["expected"] for c in cases]
    return sum(results), len(results), [c["input"] for c, ok in zip(cases, results) if not ok]

passed, total, failures = run_eval(model_v1)
print(f"{passed}/{total} passed; failing: {failures}")
```

Always report counts ("2/3") not just percentages — small sets swing a lot.

## Pitfalls
- Choosing a model on leaderboard rank alone.
- Tiny eval sets reported as precise percentages.
- LLM judges without checking them against human labels.

## Check yourself
??? question "Why can a model score high on a benchmark and still fail your task?"
    The benchmark measures something different, or the model has seen benchmark data during training.

??? question "When should you add a case to your eval set?"
    Every time you find a real failure — so it can never silently regress.

## Related
[[llms:20]] · [[rag:20]] · [[ai-agents:19]]

# 20 · Responsible AI & Safety

## In one line
Responsible AI means designing, testing and operating generative systems so
they are **safe, fair, private, transparent and accountable** — not as an
afterthought but as part of the build.

## Why it matters
Generative systems can leak data, produce harmful or biased content, be
manipulated by prompt injection, infringe rights, or mislead users. Laws such
as the EU AI Act and sector rules increasingly require risk management,
transparency and documentation.

## How it works
A practical checklist across the lifecycle:

| Stage | Questions to answer |
|---|---|
| **Design** | Who could be harmed? What must the system never do? Is a human needed in the loop? |
| **Data** | Do we have rights to it? Is personal data minimised and protected? |
| **Build** | Input/output filters, grounding, refusal behaviour, rate limits, least-privilege tools ([[ai-agents:17]]) |
| **Test** | Red-teaming, jailbreak and prompt-injection tests ([[mcp:18]]), bias checks across user groups |
| **Ship** | Disclose AI use, label generated media, give users a way to report problems |
| **Operate** | Monitor, log, review incidents, re-evaluate after every model change |

## Try it
A minimal output guard — real systems use moderation models, but the shape is
the same: check, then allow, redact or block.

```python
import re

PII = {"email": r"[\w.+-]+@[\w-]+\.[\w.]+", "phone": r"\+?\d[\d\s-]{8,}\d"}

def guard(text):
    findings = [k for k, pat in PII.items() if re.search(pat, text)]
    for k in findings:
        text = re.sub(PII[k], f"[{k} removed]", text)
    return text, findings

print(guard("Contact John at john.doe@example.com or +1 555 123 4567."))
```

## Pitfalls
- Treating safety as a single filter at the end instead of layered controls.
- Testing only with polite inputs; attackers will not be polite.
- Not re-testing after a model upgrade — behaviour changes.

## Check yourself
??? question "Name two layers of defence besides an output filter."
    Least-privilege tool permissions, grounding/citations, human approval for risky actions, input filtering, monitoring.

??? question "Why re-run safety tests after switching model versions?"
    Refusal behaviour, jailbreak resistance and bias can all change between versions.

## Related
[[ai-agents:16]] · [[ai-agents:17]] · [[prompt-engineering:12]]
