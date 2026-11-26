---
title: Vector Databases
slug: vector-databases
blurb: How similarity search works at scale — embeddings, distance metrics, exact and approximate nearest neighbours, HNSW, IVF, product quantization, filtering, hybrid search, operations and choosing a database.
---
A **vector database** stores embeddings and finds the ones nearest to a query
— fast, at scale, with filters. This track goes from the maths of similarity
to the index structures (HNSW, IVF, PQ) to operating and choosing a database.
Samples build working mini-versions of each index with `numpy`.

```mermaid
flowchart LR
  D[Data: text, images, products] --> M[Embedding model] --> V[Vectors]
  V --> IDX[(Vector index: HNSW / IVF / PQ + metadata)]
  Q[Query] --> M2[Same embedding model] --> QV[Query vector] --> IDX
  IDX --> R[Top-k nearest + metadata]
```

# 01 · What is a Vector DB

## In one line
A vector database is a database built to store high-dimensional vectors with
metadata and answer **nearest-neighbour queries** ("what is most similar to
this?") quickly over millions or billions of items.

## Why it matters
Embeddings turn meaning into geometry; a vector DB makes that geometry
searchable in production — the engine behind semantic search, RAG,
recommendations, deduplication and image search.

## How it works
Beyond a plain index library, a vector database adds database features:

| Feature | Why |
|---|---|
| ANN indexes ([[06]]) | sub-linear search over millions of vectors |
| Metadata storage + filtering ([[10]]) | "similar, but only in-stock items in EU" |
| CRUD / upserts ([[13]]) | keep vectors in sync with source data |
| Hybrid search ([[11]]) | combine keywords and vectors |
| Collections / namespaces ([[12]]) | organise data, isolate tenants |
| Sharding, replication ([[14]]) | scale and availability |
| Persistence, backups, access control | it's a database |

Forms: libraries (FAISS), extensions (pgvector), dedicated engines
(Milvus, Qdrant, Weaviate, Chroma), managed services (Pinecone, and managed
versions of the others).

## Try it
The core query every vector DB answers, brute force:

```python
import numpy as np

rng = np.random.default_rng(0)
ids = [f"doc{i}" for i in range(1000)]
vectors = rng.normal(size=(1000, 32))
vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)

def query(q, k=3):
    q = q / np.linalg.norm(q)
    scores = vectors @ q
    top = np.argsort(-scores)[:k]
    return [(ids[i], round(float(scores[i]), 3)) for i in top]

print(query(vectors[42] + 0.05 * rng.normal(size=32)))
```

Everything else in this track is about doing this **faster**, **at larger
scale** and **with filters** without losing much accuracy.

## Pitfalls
- Adding a vector DB before you need one — for 10k vectors, numpy is enough.
- Forgetting that quality is set by the embedding model, not the database.

## Check yourself
??? question "What query does a vector DB answer?"
    k nearest neighbours to a query vector, optionally with metadata filters.

??? question "Name two things a vector DB adds over an index library."
    Metadata filtering, CRUD/upserts, persistence, replication, access control.

## Related
[[02]] · [[06]] · [[rag:06]]

# 02 · Vectors and Embeddings

## In one line
A vector is an ordered list of numbers; an **embedding** is a vector produced
by a model so that the geometry (distances, directions) reflects meaning or
similarity.

## Why it matters
A vector DB is only as good as its embeddings. Knowing what an embedding
captures — and what it doesn't — tells you when vector search will work and
when you need keywords or filters.

## How it works
- **Dense embeddings:** hundreds to thousands of floats, nearly all non-zero;
  capture semantic similarity (paraphrases, synonyms, cross-language).
- **Sparse vectors:** huge dimension (vocabulary size), mostly zeros — e.g.
  BM25 or learned sparse models like SPLADE; capture exact terms.
- **Multi-vector:** one vector per token (ColBERT-style late interaction) —
  more precise, more storage.
- Models exist for text, code, images (CLIP-style), audio and multimodal
  content.
- Text embedding models are trained contrastively so that related pairs land
  close together ([[rag:05]]).

## Try it
Dense vs sparse representation of the same short texts:

```python
import numpy as np

docs = ["cheap flights to paris", "low cost air travel paris", "paris hotel deals"]
vocab = sorted({w for d in docs for w in d.split()})
sparse = np.array([[d.split().count(w) for w in vocab] for d in docs])
print("vocab size (sparse dims):", len(vocab))
print("non-zeros per doc:", (sparse > 0).sum(1).tolist())

# keyword overlap between doc 0 and doc 1 (paraphrases) is weak:
overlap = (sparse[0] > 0) & (sparse[1] > 0)
print("shared words doc0/doc1:", [w for w, o in zip(vocab, overlap) if o])
# a dense model would place doc0 and doc1 very close despite sharing only 'paris'
```

## Pitfalls
- Assuming dense embeddings handle exact IDs, numbers and rare names well.
- Embedding very long texts into one vector — meaning gets averaged away.

## Check yourself
??? question "Which representation captures paraphrases better?"
    Dense embeddings.

??? question "What is a multi-vector (late interaction) representation?"
    One vector per token, compared token-by-token at query time (e.g. ColBERT).

## Related
[[generative-ai:07]] · [[03]] · [[11]]

# 03 · Embedding Dimensions

## In one line
The dimension is how many numbers each embedding has (e.g. 384, 768, 1024,
1536, 3072); more dimensions can store more nuance but cost more memory,
compute and money.

## Why it matters
Dimension directly multiplies your storage and RAM bill and affects search
speed. At 100M vectors, going from 3072 to 768 dims is the difference between
~1.2 TB and ~0.3 TB of raw float32 data.

## How it works
- **Memory:** `vectors × dims × bytes_per_value` (4 for float32, 2 for
  float16, 1 for int8, 1/8 for binary).
- **Matryoshka embeddings:** some models are trained so that the first N
  dimensions are themselves a good embedding — you can truncate (e.g. 3072 →
  256) and re-normalise with modest quality loss.
- **Curse of dimensionality:** in high dimensions, distances between random
  points concentrate — everything looks about equally far. Real embeddings
  have structure, which is why search still works, but it explains why exact
  tree indexes (k-d trees) fail and ANN graphs are used.

## Try it

```python
import numpy as np

def storage_gb(n, dims, bytes_per=4): return n * dims * bytes_per / 1e9

for dims in (384, 768, 1536, 3072):
    print(f"{dims:>5} dims x 10M vectors: {storage_gb(10_000_000, dims):6.1f} GB float32, "
          f"{storage_gb(10_000_000, dims, 1):5.1f} GB int8")

rng = np.random.default_rng(0)
for d in (2, 32, 1024):        # distance concentration in random data
    x = rng.normal(size=(500, d))
    dist = np.linalg.norm(x[1:] - x[0], axis=1)
    print(f"d={d:>4}: farthest/nearest distance ratio = {dist.max() / dist.min():.2f}")
```

The ratio heads towards 1 as dimension grows — "near" and "far" blur for
random data.

## Pitfalls
- Truncating dimensions of a model **not** trained for it (non-Matryoshka).
- Choosing max dimensions by default; measure recall vs cost on your data.

## Check yourself
??? question "How much raw float32 memory do 1M vectors of 1536 dims need?"
    About 6.1 GB.

??? question "What makes Matryoshka embeddings special?"
    Their prefixes are valid lower-dimensional embeddings, so you can truncate them.

## Related
[[09]] · [[19]] · [[02]]

# 04 · Cosine / Dot Product

## In one line
**Cosine similarity** measures the angle between two vectors (ignoring length);
the **dot product** also rewards length; **Euclidean distance** is the
straight-line distance — and for normalised vectors all three give the same
ranking.

## Why it matters
Using the wrong metric for your embedding model silently degrades results.
Normalising vectors lets you use the fastest operation (dot product) safely.

## How it works
- `dot(a, b) = Σ aᵢbᵢ`
- `cosine(a, b) = dot(a, b) / (‖a‖‖b‖)` ∈ [−1, 1]
- `L2(a, b) = ‖a − b‖`; for unit vectors `‖a − b‖² = 2 − 2·cosine(a, b)`
- Use what the embedding model's card says. Most text models expect cosine;
  many output already-normalised vectors. Some recommendation models
  intentionally use dot product so the vector length can encode popularity or
  confidence.

## Try it

```python
import numpy as np

a = np.array([3.0, 4.0]); b = np.array([6.0, 8.0]); c = np.array([4.0, 3.0])
cos = lambda x, y: x @ y / (np.linalg.norm(x) * np.linalg.norm(y))

print("cos(a,b) =", round(float(cos(a, b)), 3), " dot(a,b) =", float(a @ b))   # same direction
print("cos(a,c) =", round(float(cos(a, c)), 3), " dot(a,c) =", float(a @ c))

rng = np.random.default_rng(0)
X = rng.normal(size=(100, 8)); X /= np.linalg.norm(X, axis=1, keepdims=True)
q = X[0]
by_cos = np.argsort(-(X @ q))[:5]
by_l2 = np.argsort(np.linalg.norm(X - q, axis=1))[:5]
print("same top-5 ranking for unit vectors:", by_cos.tolist() == by_l2.tolist())
```

## Pitfalls
- Dot product on unnormalised vectors when the model expects cosine — long
  documents may dominate.
- Building an index with one metric and querying assuming another.

## Check yourself
??? question "When do cosine, dot product and L2 rank identically?"
    When all vectors are unit-length.

??? question "Why might a recommender deliberately use dot product?"
    Vector length can encode popularity/strength, which cosine would discard.

## Related
[[rag:08]] · [[05]] · [[generative-ai:07]]

# 05 · k-Nearest Neighbors

## In one line
k-nearest-neighbour (kNN) search returns the **k** vectors closest to the
query; done exactly, it compares the query with every stored vector.

## Why it matters
Exact kNN is the gold standard: it defines "correct" results, and you measure
approximate indexes by how many of the exact top-k they recover (recall). For
small collections it is also the simplest production solution.

## How it works
- **Cost:** `O(N × d)` per query — 1M vectors × 768 dims ≈ 0.8 billion
  multiply-adds. Fine for thousands to ~1M with good BLAS/GPU; too slow for
  billions or high QPS.
- **Top-k selection:** use partial sorting (`argpartition`, a heap) instead of
  sorting all N scores.
- **Batching** many queries into one matrix multiply is far faster than
  looping.
- kNN is also a classic ML algorithm (classify by majority vote of neighbours)
  — same search, different use.

## Try it

```python
import numpy as np, time

rng = np.random.default_rng(0)
X = rng.normal(size=(200_000, 128)).astype(np.float32)
X /= np.linalg.norm(X, axis=1, keepdims=True)
Q = X[:32] + 0.01                                     # a batch of 32 queries

t = time.perf_counter()
scores = Q @ X.T                                      # (32, 200000) in one matmul
topk = np.argpartition(-scores, 10, axis=1)[:, :10]   # unordered top-10, O(N)
topk = np.take_along_axis(topk, np.argsort(-np.take_along_axis(scores, topk, 1), 1), 1)
print(f"exact top-10 for 32 queries over 200k vectors in {time.perf_counter() - t:.3f}s")
print("query 0 nearest:", topk[0][:3].tolist())
```

## Pitfalls
- Sorting all N scores for every query.
- Jumping to complex ANN indexes for a collection exact search handles fine.

## Check yourself
??? question "What is exact kNN's cost per query?"
    Proportional to N × d — every vector is compared.

??? question "Why is exact kNN still important when using ANN?"
    It provides the ground truth for measuring ANN recall.

## Related
[[06]] · [[15]] · [[rag:09]]

# 06 · Approx. NN (ANN)

## In one line
Approximate nearest-neighbour search returns **almost** the exact top-k —
typically 90–99% of it — while examining only a tiny fraction of the vectors,
making search fast at millions to billions of items.

## Why it matters
ANN is what makes vector databases practical. You trade a little recall for
orders-of-magnitude speed, and you control the trade-off with index parameters
([[15]]).

## How it works
Main families:

| Family | Idea | Examples |
|---|---|---|
| **Graph** | navigate a proximity graph greedily | HNSW ([[07]]), DiskANN/Vamana |
| **Partition / cluster** | search only the nearest clusters | IVF ([[08]]) |
| **Quantisation** | compress vectors, compare compressed codes | PQ ([[09]]), scalar, binary |
| **Hashing / trees** | LSH, random projection trees | Annoy, classic LSH |

Real systems combine them, e.g. IVF + PQ, or HNSW over quantised vectors, plus
**re-scoring** the candidates with full-precision vectors.

**Recall@k** = |ANN top-k ∩ exact top-k| / k.

## Try it
Random-hyperplane LSH: vectors on the same side of random hyperplanes share a
bucket; search only the query's bucket. More hash tables → more candidates →
higher recall.

```python
import numpy as np

rng = np.random.default_rng(1)
N, d, bits = 20_000, 64, 8
X = rng.normal(size=(N, d)); X /= np.linalg.norm(X, axis=1, keepdims=True)

def build(n_tables):
    tables = []
    for _ in range(n_tables):                       # each table: its own random hyperplanes
        planes = rng.normal(size=(bits, d))
        keys = (X @ planes.T > 0) @ (1 << np.arange(bits))
        buckets = {}
        for i, k in enumerate(keys):
            buckets.setdefault(int(k), []).append(i)
        tables.append((planes, buckets))
    return tables

def search(tables, q, k=10):
    cand = set()
    for planes, buckets in tables:                  # union of q's bucket in every table
        cand.update(buckets.get(int((planes @ q > 0) @ (1 << np.arange(bits))), []))
    cand = list(cand)
    return set(sorted(cand, key=lambda i: -(X[i] @ q))[:k]), len(cand)

for n_tables in (1, 8, 32):
    tables, rec, scanned = build(n_tables), [], []
    for qi in range(50):
        q = X[qi] + 0.3 * rng.normal(size=d) / np.sqrt(d); q /= np.linalg.norm(q)
        got, n = search(tables, q)
        rec.append(len(got & set(np.argsort(-(X @ q))[:10])) / 10); scanned.append(n)
    print(f"{n_tables:>2} tables: recall@10 {np.mean(rec):.2f}, scanned {np.mean(scanned) / N:.1%}")
```

LSH needs many tables (memory) and still scans a lot for decent recall —
compare HNSW in [[07]], which reaches ~0.96 recall@10 visiting a similar
fraction of nodes. That gap is why graph indexes became the default.

## Pitfalls
- Reporting latency without recall (any index is fast at 10% recall).
- Measuring recall on random vectors instead of your real embeddings.

## Check yourself
??? question "How is ANN recall@k defined?"
    The fraction of the exact top-k that the approximate search returns.

??? question "What is re-scoring?"
    Recomputing exact distances for ANN candidates using full-precision vectors.

## Related
[[07]] · [[08]] · [[15]]

# 07 · HNSW Index

## In one line
HNSW (Hierarchical Navigable Small World) builds a **multi-layer proximity
graph**: sparse upper layers for long jumps, a dense bottom layer for fine
search, and a greedy walk from top to bottom finds near neighbours fast.

## Why it matters
HNSW is the default index in most vector databases (pgvector, Qdrant, Weaviate,
Milvus, Elasticsearch/OpenSearch…) because it offers excellent recall/latency
and supports incremental inserts.

## How it works
- Each vector gets a random top layer (exponentially fewer nodes per higher
  layer — like a skip list).
- **Insert:** greedy-search down to its layers; connect to up to **M**
  neighbours per layer (chosen with a diversity heuristic).
- **Search:** start at the entry point on the top layer, greedily move to
  closer neighbours, drop a layer, repeat; on layer 0 run a best-first search
  keeping a candidate list of size **ef_search**.
- **Parameters:**
  - `M` (e.g. 16–64): links per node — higher = better recall, more memory.
  - `ef_construction` (e.g. 100–400): build quality vs build time.
  - `ef_search` (≥ k): query-time recall vs latency — the main runtime dial.
- **Costs:** whole graph usually in RAM; deletes are handled by marking +
  repair/rebuild; memory ≈ vectors + ~`M × 2 × 4` bytes per node of links.

## Try it
A single-layer navigable graph with best-first search — the bottom layer of
HNSW (upper layers just give a better starting point):

```python
import heapq
import numpy as np

rng = np.random.default_rng(0)
N, d, M = 3000, 32, 12
X = rng.normal(size=(N, d)); X /= np.linalg.norm(X, axis=1, keepdims=True)
S = X @ X.T
neighbours = [list(np.argsort(-S[i])[1:M + 1]) for i in range(N)]   # brute-force graph build

def search(q, k=10, ef=40, entry=0):
    sim = lambda i: float(X[i] @ q)
    visited = {entry}
    cand = [(-sim(entry), entry)]           # max-heap by similarity
    best = [(sim(entry), entry)]            # min-heap of the current best ef
    while cand:
        s, i = heapq.heappop(cand)
        if -s < best[0][0] and len(best) >= ef:
            break
        for j in neighbours[i]:
            if j not in visited:
                visited.add(j)
                sj = sim(j)
                if len(best) < ef or sj > best[0][0]:
                    heapq.heappush(cand, (-sj, j)); heapq.heappush(best, (sj, j))
                    if len(best) > ef: heapq.heappop(best)
    return [i for _, i in sorted(best, reverse=True)[:k]], len(visited)

for ef in (10, 40, 120):
    rec, vis = [], []
    for qi in rng.choice(N, 30, replace=False):
        q = X[qi] + 0.2 * rng.normal(size=d) / np.sqrt(d); q /= np.linalg.norm(q)
        got, v = search(q, ef=ef)
        rec.append(len(set(got) & set(np.argsort(-(X @ q))[:10])) / 10); vis.append(v)
    print(f"ef={ef:>3}: recall@10 {np.mean(rec):.2f}, visited {np.mean(vis) / N:.0%} of nodes")
```

Higher `ef` → higher recall, more nodes visited: the HNSW trade-off in one
loop.

## Pitfalls
- Default `ef_search` too low for your recall target — tune it.
- Under-provisioning RAM: HNSW wants the graph (and usually vectors) in memory.

## Check yourself
??? question "Which HNSW parameter do you tune at query time?"
    `ef_search`.

??? question "What does M control?"
    Links per node: recall and memory both rise with M.

## Related
[[06]] · [[08]] · [[15]]

# 08 · IVF Index

## In one line
IVF (Inverted File index) clusters vectors with k-means into `nlist`
partitions; a query searches only the **`nprobe`** nearest clusters instead of
everything.

## Why it matters
IVF is memory-efficient, simple, works well on GPUs and combines naturally with
compression (IVF-PQ) — the classic choice for very large collections, and the
basis of many FAISS and Milvus configurations.

## How it works
1. **Train:** run k-means on a sample to get `nlist` centroids (rule of thumb:
   `nlist ≈ √N` to `4√N`).
2. **Add:** assign each vector to its nearest centroid's list.
3. **Search:** find the `nprobe` closest centroids to the query, scan only
   those lists, return the top-k.
4. **Trade-off:** larger `nprobe` → higher recall, slower. Vectors near cluster
   borders are the ones missed at low `nprobe`.

Needs a training step and re-training if the data distribution drifts a lot.

## Try it

```python
import numpy as np

rng = np.random.default_rng(0)
N, d, nlist = 20_000, 32, 64
centres = rng.normal(size=(40, d)) * 3
X = centres[rng.integers(0, 40, N)] + rng.normal(size=(N, d))      # clustered data

C = X[rng.choice(N, nlist, replace=False)]                          # k-means, a few rounds
for _ in range(8):
    assign = np.argmin(((X[:, None, :] - C[None]) ** 2).sum(-1), axis=1)
    C = np.array([X[assign == c].mean(0) if (assign == c).any() else C[c] for c in range(nlist)])
lists = {c: np.where(assign == c)[0] for c in range(nlist)}

def ivf_search(q, k=10, nprobe=4):
    near = np.argsort(((C - q) ** 2).sum(1))[:nprobe]
    cand = np.concatenate([lists[c] for c in near])
    return cand[np.argsort(((X[cand] - q) ** 2).sum(1))[:k]], len(cand)

for nprobe in (1, 4, 16):
    rec, scanned = [], []
    for qi in rng.choice(N, 30, replace=False):
        q = X[qi] + 0.5 * rng.normal(size=d)
        got, n = ivf_search(q, nprobe=nprobe)
        rec.append(len(set(got) & set(np.argsort(((X - q) ** 2).sum(1))[:10])) / 10); scanned.append(n)
    print(f"nprobe={nprobe:>2}: recall@10 {np.mean(rec):.2f}, scanned {np.mean(scanned) / N:.1%}")
```

## Pitfalls
- Training centroids on too small or unrepresentative a sample.
- `nprobe = 1` in production — usually poor recall.

## Check yourself
??? question "Which IVF parameter trades recall for speed at query time?"
    `nprobe`.

??? question "Why does IVF need a training step?"
    To learn the k-means centroids that define the partitions.

## Related
[[09]] · [[07]] · [[18]]

# 09 · Product Quantization

## In one line
Product quantization (PQ) compresses each vector by splitting it into `m`
sub-vectors and replacing each with the ID of its nearest centroid in a small
codebook — e.g. 768 float32s (3 KB) become 96 bytes.

## Why it matters
At hundreds of millions of vectors, RAM is the bottleneck. PQ shrinks memory by
10–60× and makes distance computation fast via lookup tables — at the cost of
some accuracy (usually recovered by re-scoring top candidates).

## How it works
1. Split dimension `d` into `m` sub-spaces of size `d/m`.
2. For each sub-space, run k-means with 256 centroids → one byte per
   sub-vector.
3. Encode every vector as `m` bytes.
4. **Query (asymmetric distance):** for each sub-space precompute the distance
   from the query's sub-vector to all 256 centroids (an `m × 256` table); a
   vector's approximate distance is the sum of `m` table lookups.

Related compression: **scalar quantisation** (float32 → int8, 4×),
**binary quantisation** (1 bit per dim, 32×, needs re-scoring), and
**RaBitQ**-style methods with error bounds.

## Try it

```python
import numpy as np

rng = np.random.default_rng(0)
N, d, m, ks = 5000, 32, 8, 256
X = rng.normal(size=(N, d)).astype(np.float32)
sub = d // m
codebooks, codes = [], np.empty((N, m), dtype=np.uint8)
for j in range(m):
    S = X[:, j * sub:(j + 1) * sub]
    C = S[rng.choice(N, ks, replace=False)]
    for _ in range(6):                                           # quick k-means
        a = np.argmin(((S[:, None] - C[None]) ** 2).sum(-1), 1)
        C = np.array([S[a == c].mean(0) if (a == c).any() else C[c] for c in range(ks)])
    codebooks.append(C); codes[:, j] = np.argmin(((S[:, None] - C[None]) ** 2).sum(-1), 1)

q = X[7] + 0.1 * rng.normal(size=d).astype(np.float32)
table = np.stack([((codebooks[j] - q[j * sub:(j + 1) * sub]) ** 2).sum(1) for j in range(m)])  # (m, 256)
approx = table[np.arange(m), codes].sum(1)                       # m lookups per vector
exact_top = set(np.argsort(((X - q) ** 2).sum(1))[:10])
pq_top100 = np.argsort(approx)[:100]
rescored = set(pq_top100[np.argsort(((X[pq_top100] - q) ** 2).sum(1))][:10])
print(f"memory: {X.nbytes / 1e6:.2f} MB -> {codes.nbytes / 1e6:.3f} MB")
print("recall@10 PQ only:", len(set(np.argsort(approx)[:10]) & exact_top) / 10,
      "| PQ top-100 + re-score:", len(rescored & exact_top) / 10)
```

## Pitfalls
- Using PQ without re-scoring when you need high precision.
- Too few sub-quantisers (`m`) → heavy accuracy loss.

## Check yourself
??? question "How many bytes does PQ with m=96 and 256 centroids use per vector?"
    96 bytes — one per sub-vector.

??? question "How does PQ compute distances quickly?"
    Precomputed query-to-centroid tables; each vector's distance is a sum of lookups.

## Related
[[08]] · [[19]] · [[llms:14]]

# 10 · Metadata Filtering

## In one line
Metadata filtering combines similarity search with conditions on stored
attributes — `category = "shoes" AND price < 100 AND tenant = "acme"` — so
results are both similar and valid.

## Why it matters
Almost every real query has constraints: permissions, language, date, stock,
tenant. Doing filtering badly either returns wrong items or destroys recall
and latency.

## How it works
Three strategies:

| Strategy | How | Problem |
|---|---|---|
| **Post-filter** | ANN top-k, then drop non-matching | may return < k results when the filter is selective |
| **Pre-filter** | find matching IDs, exact search among them | slow if many match |
| **Filtered ANN (in-search)** | traverse the index but only accept matching nodes | needs engine support; graph can fragment under very selective filters |

Modern engines pick a strategy per query based on filter selectivity (e.g.
switch to brute force when only a few thousand items match) and use payload
indexes on filtered fields. Index the fields you filter on.

## Try it
Why post-filtering fails with selective filters:

```python
import numpy as np

rng = np.random.default_rng(0)
N = 50_000
X = rng.normal(size=(N, 16)); X /= np.linalg.norm(X, axis=1, keepdims=True)
lang = rng.choice(["en", "de", "fr", "is"], size=N, p=[0.7, 0.2, 0.09, 0.01])
q = rng.normal(size=16); q /= np.linalg.norm(q)
scores = X @ q

top_k_unfiltered = np.argsort(-scores)[:10]
post = [i for i in top_k_unfiltered if lang[i] == "is"]
pre_ids = np.where(lang == "is")[0]
pre = pre_ids[np.argsort(-scores[pre_ids])[:10]]
print("post-filter results:", len(post), "| pre-filter results:", len(pre))
```

## Pitfalls
- Post-filtering with a tiny `k` and a selective filter.
- Not indexing filter fields — every query scans payloads.

## Check yourself
??? question "When is post-filtering acceptable?"
    When the filter matches a large fraction of items (low selectivity), or you over-fetch generously.

??? question "What should engines do when a filter matches very few items?"
    Switch to exact search over the matching items.

## Related
[[rag:11]] · [[12]] · [[11]]

# 11 · Hybrid Search

## In one line
Hybrid search runs **dense (vector)** and **sparse (keyword)** retrieval and
fuses the results, capturing both meaning and exact terms.

## Why it matters
Dense vectors miss exact matches (SKUs, error codes, names); keyword search
misses paraphrases. Hybrid is consistently more robust — many vector databases
now support it natively.

## How it works
Approaches:

1. **Two queries + fusion:** dense top-k and BM25 top-k, merged with
   **Reciprocal Rank Fusion** or weighted normalised scores
   (`α·dense + (1−α)·sparse`). Walkthrough in [[rag:10]].
2. **Sparse vectors in the vector DB:** store a sparse vector (BM25 weights or
   learned sparse like SPLADE) next to the dense one and query both in one
   request.
3. **Re-rank** the fused list with a cross-encoder for the final order.

Tune `α` (or RRF's `k`) on a labelled query set.

## Try it
Weighted score fusion with min–max normalisation, sweeping α:

```python
import numpy as np

docs = ["d1", "d2", "d3", "d4"]
dense = np.array([0.82, 0.80, 0.40, 0.75])     # cosine scores
sparse = np.array([0.0, 7.5, 0.0, 2.1])        # BM25 scores, different scale

def norm(x): return (x - x.min()) / (x.max() - x.min() + 1e-9)

for alpha in (1.0, 0.5, 0.0):
    fused = alpha * norm(dense) + (1 - alpha) * norm(sparse)
    print(f"alpha={alpha}: ranking {[docs[i] for i in np.argsort(-fused)]}")
```

## Pitfalls
- Adding raw BM25 and cosine scores (different scales).
- Fixing α by gut feel instead of measuring.

## Check yourself
??? question "What does α = 1 mean in weighted fusion?"
    Pure dense (vector) ranking.

??? question "Name a learned sparse representation."
    SPLADE.

## Related
[[rag:10]] · [[02]] · [[rag:12]]

# 12 · Namespaces & Collections

## In one line
**Collections** (or indexes/tables) group vectors that share a schema,
dimension and metric; **namespaces** (or partitions/tenants) subdivide a
collection — often one per customer — so queries only touch their own slice.

## Why it matters
Data organisation decides isolation, performance and cost. Multi-tenant SaaS
apps must guarantee tenant A never sees tenant B's vectors, and that one
large tenant doesn't slow everyone down.

## How it works
Patterns for multi-tenancy:

| Pattern | Isolation | Scale |
|---|---|---|
| Collection per tenant | strongest | many collections = overhead; fine for few large tenants |
| Namespace/partition per tenant | strong, engine-enforced | good for many tenants |
| Shared collection + `tenant_id` filter | weakest — relies on every query filtering | simplest; needs filter discipline |

Rules: one embedding model + dimension + metric per collection; separate
collections for different content types if their models differ; enforce
tenant scoping in server-side code, never from the LLM or client input.

## Try it

```python
class Collection:
    def __init__(self, dim): self.dim, self.namespaces = dim, {}
    def upsert(self, ns, id_, vec):
        assert len(vec) == self.dim, "dimension mismatch"
        self.namespaces.setdefault(ns, {})[id_] = vec
    def query(self, ns, vec, k=2):
        items = self.namespaces.get(ns, {})                  # only this tenant's data
        return sorted(items, key=lambda i: -sum(a * b for a, b in zip(items[i], vec)))[:k]

docs = Collection(dim=3)
docs.upsert("tenant-acme", "a1", [1, 0, 0]); docs.upsert("tenant-acme", "a2", [0, 1, 0])
docs.upsert("tenant-globex", "g1", [1, 0, 0])
print(docs.query("tenant-acme", [1, 0, 0]))    # never returns g1
```

## Pitfalls
- Relying on the client to pass the tenant filter.
- Mixing vectors from different embedding models in one collection.

## Check yourself
??? question "What must all vectors in a collection share?"
    Embedding model (space), dimension and distance metric.

??? question "Which multi-tenancy pattern is weakest?"
    A shared collection relying on a tenant_id filter in every query.

## Related
[[10]] · [[14]] · [[rag:11]]

# 13 · Upserts and Deletes

## In one line
**Upsert** inserts a vector or replaces the existing one with the same ID;
**delete** removes vectors by ID or filter — together they keep the index in
sync with changing source data.

## Why it matters
Stale vectors cause stale answers. Deletes also matter for compliance (a user's
"delete my data" request must remove their embeddings too).

## How it works
- Use **deterministic IDs** (`doc_id#chunk_no`) so re-indexing a document
  overwrites rather than duplicates.
- When a document's chunk count shrinks, delete chunks by `doc_id` first, then
  upsert the new ones.
- Engines usually implement deletes as **tombstones** (mark deleted, skip in
  search) and clean up during compaction/segment merges — space is reclaimed
  later, and heavy churn can degrade graph indexes until rebuilt.
- Most systems are **eventually consistent**: a just-upserted vector may take a
  moment to become searchable.

## Try it

```python
index = {}                                        # id -> (doc_id, text)

def upsert_document(doc_id, chunks):
    for key in [k for k, v in index.items() if v[0] == doc_id]:
        del index[key]                            # delete old chunks by doc_id
    for n, text in enumerate(chunks):
        index[f"{doc_id}#{n}"] = (doc_id, text)   # deterministic ids

upsert_document("pricing", ["Pro is $20", "Team is $50", "Enterprise: call us"])
upsert_document("pricing", ["Pro is $25", "Team is $60"])      # doc got shorter
print(sorted(index))      # no orphaned pricing#2
```

## Pitfalls
- Random UUIDs per chunk → duplicates on every re-index.
- Forgetting embeddings in "delete user data" workflows.

## Check yourself
??? question "Why delete by doc_id before upserting a changed document?"
    The new version may have fewer chunks; old extra chunks would linger.

??? question "What is a tombstone?"
    A marker that hides a deleted record until compaction physically removes it.

## Related
[[rag:07]] · [[14]] · [[12]]

# 14 · Sharding and Replication

## In one line
**Sharding** splits a collection across machines so each holds part of the
data; **replication** keeps copies of each shard so the system survives
failures and serves more queries.

## Why it matters
When vectors no longer fit in one machine's RAM, or one machine cannot handle
the queries per second, you shard; when downtime is unacceptable, you
replicate.

## How it works
- **Sharding by hash of ID:** even spread; every query fans out to all shards
  (scatter–gather) and results are merged.
- **Sharding by key (e.g. tenant):** a tenant's query hits one shard; risk of
  hot spots.
- **Replication factor** (e.g. 2–3): reads can go to any replica (more QPS);
  writes must reach replicas (consistency choices).
- **Scaling rules of thumb:** more data → more shards; more QPS → more
  replicas.
- Merging: each shard returns its local top-k; the coordinator merges to a
  global top-k (correct because the global top-k is within the union of local
  top-ks).

## Try it
Scatter–gather across shards gives the same result as a single index:

```python
import numpy as np

rng = np.random.default_rng(0)
X = rng.normal(size=(9000, 16)); ids = np.arange(9000)
n_shards = 3
shards = [(X[ids % n_shards == s], ids[ids % n_shards == s]) for s in range(n_shards)]   # hash sharding
q = rng.normal(size=16)

def local_topk(vecs, vid, k): s = vecs @ q; o = np.argsort(-s)[:k]; return list(zip(s[o], vid[o]))
partials = [hit for vecs, vid in shards for hit in local_topk(vecs, vid, 5)]   # scatter
merged = [int(i) for _, i in sorted(partials, reverse=True)[:5]]                 # gather
single = np.argsort(-(X @ q))[:5].tolist()
print(merged == single, merged)
```

## Pitfalls
- Too many small shards — fan-out overhead dominates latency.
- Sharding by a skewed key (one tenant much bigger than the rest).

## Check yourself
??? question "Why is merging local top-k results correct?"
    Any global top-k item must be in its own shard's top-k.

??? question "More QPS needed, same data: shards or replicas?"
    Replicas.

## Related
[[19]] · [[15]] · [[12]]

# 15 · Recall vs Latency

## In one line
Every ANN index trades **recall** (how many true neighbours you find) against
**latency/throughput** and **memory**; you pick an operating point on that
curve by tuning parameters like `ef_search` or `nprobe`.

## Why it matters
"Fast" is meaningless without "how accurate". The right point depends on the
product: RAG might need recall@10 ≥ 0.95; a "related items" widget might accept
0.85 for half the latency.

## How it works
Process:

1. Build ground truth: exact top-k for a few hundred **real** queries ([[05]]).
2. Sweep a parameter (`ef_search` 16 → 512, or `nprobe` 1 → 128).
3. For each value record recall@k, p50/p95/p99 latency, QPS.
4. Choose the cheapest setting meeting your recall target; re-check when data
   grows or changes.

Public benchmarks (e.g. ann-benchmarks, VectorDBBench) plot these curves, but
results depend on dataset, hardware and filters — test on your data.

## Try it
A sweep on the IVF-style index from [[08]], in compact form:

```python
import numpy as np, time

rng = np.random.default_rng(3)
N, d, nlist = 30_000, 32, 128
X = rng.normal(size=(N, d)).astype(np.float32)
C = X[rng.choice(N, nlist, replace=False)]
assign = np.argmax(X @ C.T, axis=1)
lists = [np.where(assign == c)[0] for c in range(nlist)]
queries = X[rng.choice(N, 50, replace=False)] + 0.3 * rng.normal(size=(50, d)).astype(np.float32)
truth = [set(np.argsort(-(X @ q))[:10]) for q in queries]

for nprobe in (1, 4, 16, 64):
    t, rec = time.perf_counter(), []
    for q, gt in zip(queries, truth):
        cand = np.concatenate([lists[c] for c in np.argsort(-(C @ q))[:nprobe]])
        rec.append(len(set(cand[np.argsort(-(X[cand] @ q))[:10]]) & gt) / 10)
    ms = (time.perf_counter() - t) / len(queries) * 1000
    print(f"nprobe={nprobe:>3}: recall@10={np.mean(rec):.2f}  {ms:.2f} ms/query")
```

## Pitfalls
- Tuning on random vectors; real embeddings behave differently.
- Reporting average latency only — tail latency (p99) is what users feel.

## Check yourself
??? question "What do you need before you can measure recall?"
    Exact ground-truth neighbours for a representative query set.

??? question "Name one HNSW and one IVF knob on this curve."
    `ef_search` (HNSW) and `nprobe` (IVF).

## Related
[[06]] · [[07]] · [[rag:09]]

# 16 · Pinecone, Milvus, Qdrant

## In one line
Pinecone, Milvus and Qdrant are popular **dedicated** vector databases: Pinecone
is a fully managed service; Milvus and Qdrant are open source (with managed
cloud offerings) built for large-scale, filtered vector search.

## Why it matters
Choosing a dedicated engine is an architecture decision: it affects operations,
cost model, features (hybrid, filtering, multi-tenancy) and lock-in.

## How it works
High-level positioning (features change quickly — verify current docs):

| | Pinecone | Milvus | Qdrant |
|---|---|---|---|
| Model | managed SaaS (serverless) | open source (Apache-2.0) + managed (Zilliz) | open source (Apache-2.0) + managed cloud |
| Written in | — (closed) | Go/C++ | Rust |
| Indexes | managed/automatic | many: HNSW, IVF variants, DiskANN, GPU indexes | HNSW with quantisation options |
| Strengths | zero ops, namespaces, simple API | very large scale, distributed architecture, GPU | rich payload filtering, efficiency, easy self-hosting |
| Hybrid | sparse-dense vectors | sparse + dense, BM25 functions | sparse vectors + fusion queries |

Also common: **Weaviate** (open source, modules for vectorisation and hybrid),
**Elasticsearch/OpenSearch** (vector search inside a search engine), **Redis**,
**MongoDB Atlas Vector Search**, **LanceDB**, **Vespa**.

Selection questions: How many vectors now / in 2 years? QPS? Filter
complexity? Multi-tenancy model? Managed vs self-host? Existing stack?

## Try it
A scoring sheet you can adapt — weights reflect *your* priorities:

```python
criteria = {"zero_ops": 3, "self_host": 1, "billion_scale": 1, "rich_filters": 2, "hybrid": 2}
scores = {   # example 0-2 scores - replace with your own after reading current docs and running a pilot
    "Pinecone": {"zero_ops": 2, "self_host": 0, "billion_scale": 2, "rich_filters": 1, "hybrid": 2},
    "Milvus":   {"zero_ops": 1, "self_host": 2, "billion_scale": 2, "rich_filters": 2, "hybrid": 2},
    "Qdrant":   {"zero_ops": 1, "self_host": 2, "billion_scale": 2, "rich_filters": 2, "hybrid": 2},
}
for db, s in sorted(scores.items(), key=lambda kv: -sum(criteria[c] * kv[1][c] for c in criteria)):
    print(db, sum(criteria[c] * s[c] for c in criteria))
```

## Pitfalls
- Choosing from feature tables alone — run a pilot with your data and queries.
- Ignoring egress, storage and per-query pricing in managed services.

## Check yourself
??? question "Which of the three is managed-only?"
    Pinecone.

??? question "What should decide between them?"
    Your scale, QPS, filtering and tenancy needs, ops preference and a pilot on your data.

## Related
[[17]] · [[18]] · [[01]]

# 17 · pgvector

## In one line
**pgvector** is a PostgreSQL extension that adds a `vector` column type,
distance operators and ANN indexes (HNSW, IVFFlat), so you can do vector search
inside the database you already run.

## Why it matters
For many teams it is the best first choice: one database, transactions, joins
with your business tables, SQL filters, existing backups and access control —
and it scales comfortably to millions of vectors.

## How it works
```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE chunks (
  id        bigserial PRIMARY KEY,
  doc_id    text NOT NULL,
  tenant_id text NOT NULL,
  content   text NOT NULL,
  embedding vector(1536)
);

-- HNSW index for cosine distance
CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);

-- top-5 for a tenant: <=> is cosine distance, <-> L2, <#> negative inner product
SET hnsw.ef_search = 100;
SELECT id, content, 1 - (embedding <=> $1) AS similarity
FROM chunks
WHERE tenant_id = $2
ORDER BY embedding <=> $1
LIMIT 5;
```

Notes: `halfvec` (16-bit) and `bit` types reduce storage; `sparsevec` supports
sparse vectors; iterative index scans help with selective filters (pgvector
0.8+); combine with Postgres full-text search (`tsvector`) for hybrid. Check
your installed version's docs for exact features and limits.

## Try it
The same query pattern simulated in Python (no database needed) — note the
operator is a **distance**, so ORDER BY ascending:

```python
import numpy as np

rows = [  # (id, tenant, embedding)
    (1, "acme", np.array([1.0, 0.0])), (2, "acme", np.array([0.7, 0.7])),
    (3, "globex", np.array([1.0, 0.1])), (4, "acme", np.array([0.0, 1.0]))]

def cosine_distance(a, b): return 1 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b))   # what <=> computes

q = np.array([0.9, 0.3])
result = sorted((cosine_distance(e, q), i) for i, t, e in rows if t == "acme")[:2]
print([(i, round(float(1 - dist), 3)) for dist, i in result])   # (id, similarity)
```

## Pitfalls
- Forgetting `<=>` is distance (smaller = closer), not similarity.
- Building the index before bulk loading (slower) or without enough
  `maintenance_work_mem`.

## Check yourself
??? question "Which pgvector operator is cosine distance?"
    `<=>`.

??? question "Name one advantage of pgvector over a separate vector DB."
    Joins and transactions with business data, one system to operate, SQL filters, existing backups.

## Related
[[16]] · [[07]] · [[rag:06]]

# 18 · Chroma and FAISS

## In one line
**Chroma** is an open-source, developer-friendly embedding database popular for
prototypes and small-to-medium apps; **FAISS** (Meta) is a high-performance
C++/Python **library** of vector indexes (flat, IVF, PQ, HNSW, GPU), not a full
database.

## Why it matters
They are the usual starting points: Chroma to get a RAG prototype running in
minutes, FAISS when you need raw search speed and fine control inside your own
service or offline batch jobs.

## How it works
**Chroma:** collections with documents, metadata and embeddings; can embed
text for you with a configured embedding function; runs in-process,
client–server or hosted.

```python
# illustrative — requires: pip install chromadb
import chromadb
client = chromadb.Client()
col = client.create_collection("docs")
col.add(ids=["1", "2"], documents=["Refunds within 30 days", "Shipping takes 3-5 days"],
        metadatas=[{"topic": "refunds"}, {"topic": "shipping"}])
print(col.query(query_texts=["how long for a refund?"], n_results=1))
```

**FAISS:** you bring the vectors; pick an index by factory string
(`"Flat"`, `"IVF1024,PQ64"`, `"HNSW32"`), train if needed, add, search. No
metadata storage or filtering beyond ID selectors — you keep that elsewhere.

```python
# illustrative — requires: pip install faiss-cpu
import faiss, numpy as np
d = 128
xb = np.random.rand(100_000, d).astype("float32")
index = faiss.index_factory(d, "IVF256,PQ16")
index.train(xb); index.add(xb)
index.nprobe = 16
D, I = index.search(xb[:5], 10)
```

## Try it
The concepts behind FAISS's factory strings, mapped to pages in this track:

```python
FACTORY = {
    "Flat": "exact kNN (see 05)",
    "IVF1024,Flat": "IVF with 1024 lists, exact vectors in lists (see 08)",
    "IVF1024,PQ64": "IVF + product quantisation, 64 bytes/vector (see 08, 09)",
    "HNSW32": "HNSW graph with M=32 (see 07)",
}
for k, v in FACTORY.items():
    print(f"{k:<14} -> {v}")
```

## Pitfalls
- Using FAISS as if it were a database (no metadata, persistence is manual).
- Keeping a prototype Chroma setup in production without planning for scale,
  backups and multi-tenancy.

## Check yourself
??? question "Does FAISS store metadata for filtering?"
    No — it is an index library; metadata lives elsewhere.

??? question "What does `IVF256,PQ16` mean?"
    IVF with 256 clusters, vectors compressed by PQ into 16 bytes.

## Related
[[16]] · [[08]] · [[09]]

# 19 · Scaling to Billions

## In one line
At billions of vectors, raw float storage reaches terabytes, so systems combine
**compression**, **disk-based indexes**, **sharding** and **tiered storage** to
keep latency low and cost sane.

## Why it matters
Web-scale search, large recommendation systems and big document archives need
it — and the cost of a naive design (all float32 in RAM) is enormous.

## How it works
Back-of-envelope: 1B × 768 dims × 4 bytes ≈ **3 TB** of raw vectors (before
index overhead).

Techniques:

- **Quantisation** ([[09]]): int8 (4×), PQ (16–64×), binary (32×) — with
  re-scoring of top candidates from full vectors on SSD.
- **Disk-based graph indexes** (DiskANN/Vamana): graph and full vectors on
  SSD, compressed vectors in RAM; a few SSD reads per query.
- **Smaller embeddings:** Matryoshka truncation or lower-dim models ([[03]]).
- **Sharding + replicas** ([[14]]); **tiering** hot vs cold data; object
  storage-backed serverless engines.
- **GPU indexing** for building and high-QPS search.

## Try it

```python
def plan(n_vectors, dims):
    raw_tb = n_vectors * dims * 4 / 1e12
    options = {
        "float32 in RAM": raw_tb,
        "int8 in RAM": raw_tb / 4,
        "PQ 64 bytes in RAM (+ full on SSD)": n_vectors * 64 / 1e12,
        "binary in RAM (+ re-score from SSD)": n_vectors * dims / 8 / 1e12,
    }
    for name, tb in options.items():
        print(f"{name:<38} {tb * 1000:>8,.0f} GB RAM")

plan(1_000_000_000, 768)
```

## Pitfalls
- Designing for billions when you have millions — complexity has a cost.
- Compressing without measuring recall after re-scoring.

## Check yourself
??? question "Roughly how big are 1B 768-dim float32 vectors?"
    About 3 TB.

??? question "What does DiskANN keep in RAM?"
    Compressed (PQ) vectors; the graph and full vectors live on SSD.

## Related
[[09]] · [[14]] · [[03]]

# 20 · RAG, Search, Recs

## In one line
Vector databases power three big application families — **RAG** (retrieve
context for an LLM), **semantic search** (find documents/products by meaning)
and **recommendations** (find items similar to what a user likes) — plus
deduplication, clustering and anomaly detection.

## Why it matters
The same primitive — nearest neighbours — serves very different products;
each needs a different embedding, filter and ranking design.

## How it works

| Use | Query vector | Stored vectors | Key extras |
|---|---|---|---|
| **RAG** | the question | document chunks | hybrid search, re-ranking, citations ([[rag:02]]) |
| **Semantic search** | the search text (or an image) | documents, products, images | filters/facets, hybrid, business ranking |
| **Recommendations** | a user or item embedding | item embeddings | dot product, popularity, freshness, diversity |
| **Dedup / clustering** | each item | all items | similarity threshold, union-find |

Recommendation systems often use a **two-tower** model (user tower, item tower)
trained so `user · item` predicts engagement; ANN retrieves candidates, then a
ranking model orders them.

## Try it
Item-to-item recommendations and near-duplicate detection with one index:

```python
import numpy as np

items = ["running shoes", "trail running shoes", "yoga mat", "running socks", "yoga block", "Running Shoes "]
vec = {  # stand-in embeddings
    "running shoes": [0.9, 0.1, 0.0], "trail running shoes": [0.85, 0.15, 0.05],
    "yoga mat": [0.0, 0.1, 0.95], "running socks": [0.7, 0.3, 0.0],
    "yoga block": [0.05, 0.1, 0.9], "Running Shoes ": [0.9, 0.1, 0.01]}
X = np.array([vec[i] for i in items]); X /= np.linalg.norm(X, axis=1, keepdims=True)
S = X @ X.T

liked = items.index("yoga mat")
recs = [items[j] for j in np.argsort(-S[liked]) if j != liked][:2]
print("because you liked 'yoga mat':", recs)

dupes = [(items[i], items[j]) for i in range(len(items)) for j in range(i + 1, len(items)) if S[i, j] > 0.999]
print("near-duplicates:", dupes)
```

## Pitfalls
- Using a text-search embedding for recommendations without training on
  behaviour data.
- Recommending only the nearest items — users also want diversity.

## Check yourself
??? question "What is a two-tower model?"
    Separate user and item encoders trained so their dot product predicts engagement.

??? question "Which application most needs citations and re-ranking?"
    RAG.

## Related
[[rag:01]] · [[11]] · [[01]]
