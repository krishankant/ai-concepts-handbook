---
title: RAG
slug: rag
blurb: Retrieval-Augmented Generation end to end — loading, chunking, embedding, indexing, retrieving, re-ranking, prompting with context, citing, and measuring whether it works.
---
**Retrieval-Augmented Generation (RAG)** answers questions by first *finding*
relevant passages from your own data and then asking the model to answer
*from those passages*. It is the most common way to put private, current
knowledge behind an LLM.

This track follows the pipeline in order. Concept pages build on a small toy
corpus so you can run each step yourself with nothing but Python and `numpy`.

```mermaid
flowchart LR
  subgraph Offline indexing
    L[Load docs] --> C[Chunk] --> E[Embed] --> I[(Index)]
  end
  subgraph Online answering
    Q[Question] --> R[Rewrite] --> S[Retrieve top-k] --> RR[Re-rank] --> P[Augment prompt] --> G[LLM answer + citations]
  end
  I --> S
```

# 01 · Why RAG

## In one line
RAG gives a model the **right documents at question time**, so it can answer
from facts it was never trained on — your policies, product docs, tickets or
yesterday's news.

## Why it matters
LLMs have three knowledge problems: a **training cutoff**, **no access to
private data**, and **hallucination** when they do not know. RAG addresses all
three without retraining the model, and it lets you show *where* an answer came
from.

## How it works
Compare the options for "teach the model our knowledge":

| Approach | Fresh data? | Private data? | Citations? | Cost to update |
|---|---|---|---|---|
| Rely on the model | no | no | no | — |
| Paste everything in the prompt | yes | yes | sort of | huge per-query cost; limited by context |
| Fine-tune | no (stale at train time) | yes | no | retrain each update |
| **RAG** | **yes** | **yes** | **yes** | **re-index changed docs** |

RAG = **search engine + LLM**. The search part decides quality more than most
people expect: if the right passage is not retrieved, no model can answer
correctly.

## Try it
The smallest possible RAG: keyword retrieval + a prompt.

```python
docs = {
    "refunds.md": "Refunds are available within 30 days of purchase with a receipt.",
    "shipping.md": "Standard shipping takes 3-5 business days. Express is next day.",
    "warranty.md": "Electronics carry a one-year limited warranty.",
}

def retrieve(question, k=1):
    q = set(question.lower().split())
    score = lambda text: len(q & set(text.lower().replace(".", "").split()))
    return sorted(docs.items(), key=lambda kv: -score(kv[1]))[:k]

question = "How many days do I have for refunds?"
context = "\n".join(f"[{name}] {text}" for name, text in retrieve(question))
prompt = f"Answer only from the context. Cite the file.\n\nContext:\n{context}\n\nQuestion: {question}"
print(prompt)
```

Send `prompt` to any LLM and it can answer "30 days [refunds.md]" — a fact it
never saw in training.

## Pitfalls
- Blaming the LLM when retrieval failed. Always log what was retrieved.
- Using RAG for things that are not lookups (e.g. "change your writing
  style") — that is prompting or fine-tuning.

## Check yourself
??? question "The answer is wrong but the right document exists. What do you inspect first?"
    The retrieved chunks. Most RAG failures are retrieval failures.

??? question "Why is RAG usually preferred over fine-tuning for company knowledge?"
    It stays current with a re-index, works with private data, and can cite sources.

## Related
[[02]] · [[generative-ai:13]] · [[20]]

# 02 · RAG Architecture

## In one line
A RAG system has an **offline indexing pipeline** (load → chunk → embed →
store) and an **online query pipeline** (rewrite → retrieve → re-rank →
augment → generate → cite).

## Why it matters
Each box is a separate knob with separate failure modes. Thinking in stages
lets you debug ("is it chunking or ranking?") and improve one step at a time.

## How it works

| Stage | Job | Typical choices |
|---|---|---|
| Load ([[03]]) | turn files into clean text + metadata | PDF/HTML parsers, OCR |
| Chunk ([[04]]) | split text into retrievable pieces | fixed size + overlap, by heading, semantic |
| Embed ([[05]]) | vectors for meaning | hosted or open-source embedding models |
| Store/Index ([[06]], [[07]]) | fast nearest-neighbour search | pgvector, Qdrant, Pinecone, FAISS… |
| Rewrite ([[13]]) | make the query searchable | expansion, decomposition, HyDE |
| Retrieve ([[08]]–[[11]]) | candidates | vector, BM25, hybrid, filters |
| Re-rank ([[12]]) | best few from many | cross-encoder / LLM re-ranker |
| Augment ([[14]]) | build the prompt | context ordering, instructions |
| Generate + cite ([[16]]) | answer with sources | grounded prompt, citation format |

"Naive RAG" is load → chunk → embed → top-k → prompt. "Advanced RAG" adds
rewriting, hybrid search and re-ranking. "Agentic RAG" lets the model decide
when and what to retrieve ([[19]]).

## Try it
The whole architecture as a pipeline of plain functions — swap any stage
without touching the others.

```python
from dataclasses import dataclass

@dataclass
class Chunk:
    doc: str
    text: str

def load(): return {"faq.md": "Reset your password from Settings. Password must be 12+ characters."}
def chunk(docs): return [Chunk(d, s.strip()) for d, t in docs.items() for s in t.split(".") if s.strip()]
def retrieve(q, chunks, k=2):
    words = set(q.lower().split())
    return sorted(chunks, key=lambda c: -len(words & set(c.text.lower().split())))[:k]
def augment(q, hits): return "Context:\n" + "\n".join(f"[{h.doc}] {h.text}" for h in hits) + f"\n\nQ: {q}"

index = chunk(load())                          # offline
q = "how do I reset my password"
print(augment(q, retrieve(q, index)))          # online
```

## Pitfalls
- Tuning the LLM prompt for weeks while chunking is broken.
- No logging between stages — you cannot debug what you cannot see.

## Check yourself
??? question "Which stages run offline?"
    Loading, chunking, embedding and indexing.

??? question "What distinguishes 'advanced' from 'naive' RAG?"
    Extra retrieval-quality stages such as query rewriting, hybrid search and re-ranking.

## Related
[[01]] · [[19]] · [[vector-databases:20]]

# 03 · Document Loading

## In one line
Document loading turns PDFs, web pages, docs, slides, tickets and databases
into **clean text plus metadata** that the rest of the pipeline can use.

## Why it matters
Garbage in, garbage retrieved. Broken tables, duplicated headers and footers,
lost headings or scrambled two-column PDFs silently ruin retrieval quality —
and no downstream trick fixes text that was extracted wrong.

## How it works
For each source type pick a parser and keep structure:

- **PDF:** text extraction for digital PDFs; OCR for scans; layout-aware
  parsers for tables and columns.
- **HTML:** strip navigation, ads and footers; keep headings and lists.
- **Office docs / slides:** extract by section and slide.
- **Structured data (SQL, CSV, APIs):** often better queried directly than
  embedded.

Always capture **metadata**: source path/URL, title, section heading, page
number, last-modified date, access permissions. You will need it for filters
([[11]]), citations ([[16]]) and security.

## Try it
Load HTML into sections with headings as metadata, using only the standard
library.

```python
from html.parser import HTMLParser

class SectionParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.sections, self.heading, self.buf, self.skip, self.in_h = [], "Intro", [], False, False
    def handle_starttag(self, tag, attrs):
        if tag in ("nav", "footer", "script"): self.skip = True
        if tag in ("h1", "h2"):
            self.flush(); self.in_h = True
    def handle_endtag(self, tag):
        if tag in ("nav", "footer", "script"): self.skip = False
        if tag in ("h1", "h2"): self.in_h = False
    def handle_data(self, data):
        if self.skip or not data.strip(): return
        if self.in_h: self.heading = data.strip()
        else: self.buf.append(data.strip())
    def flush(self):
        if self.buf: self.sections.append({"heading": self.heading, "text": " ".join(self.buf)})
        self.buf = []

html = "<nav>Home | About</nav><h1>Returns</h1><p>30 days with receipt.</p><h2>Exceptions</h2><p>Sale items are final.</p><footer>(c) Shop</footer>"
p = SectionParser(); p.feed(html); p.flush()
for s in p.sections: print(s)
```

## Pitfalls
- Indexing boilerplate (menus, cookie banners) that then out-ranks real content.
- Losing table structure — convert tables to Markdown or row-wise sentences.
- Ignoring document-level permissions, then showing users content they may not see.

## Check yourself
??? question "Why keep the section heading as metadata?"
    It helps retrieval, gives citations a precise location, and can be prepended to chunks for context.

??? question "When should you not embed a data source at all?"
    When it is structured data better answered by an exact query (SQL/API), e.g. order status.

## Related
[[04]] · [[11]] · [[16]]

# 04 · Chunking Strategies

## In one line
Chunking splits documents into passages small enough to retrieve precisely but
large enough to carry a complete thought.

## Why it matters
Chunk size is one of the highest-impact RAG settings. Too big: the vector
blurs several topics and wastes context. Too small: the chunk loses the
information needed to answer ("it costs $20" — what does?).

## How it works
Common strategies:

| Strategy | How | Good for |
|---|---|---|
| Fixed size + overlap | e.g. 300–800 tokens, 10–20% overlap | quick baseline |
| Recursive / structural | split by headings → paragraphs → sentences | docs with structure |
| Semantic | start a new chunk where meaning shifts (embedding distance jumps) | long, unstructured text |
| Document-specific | per FAQ entry, per function, per ticket | natural units |
| Parent–child | retrieve small chunks, return their larger parent section | precision *and* context |

Two tricks that help almost always:

- **Prepend context** — add the document title and heading to every chunk
  ("Refund policy › Exceptions: sale items are final").
- **Overlap** so sentences cut at a boundary appear in both neighbours.

## Try it

```python
def chunk_words(text, size=12, overlap=3):
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words) - overlap, 1), step)]

doc = ("Our premium plan costs 20 dollars per month. It includes unlimited projects, "
       "priority support and SSO. Annual billing gives two months free. "
       "Cancel any time from the billing page.")
for i, c in enumerate(chunk_words(doc)):
    print(i, "|", c)
```

Notice the overlap: each chunk starts with the last 3 words of the previous
one ("includes unlimited projects", "gives two months"), so a sentence cut at
a boundary still appears whole in a neighbour.

## Pitfalls
- One chunk size for every source — FAQs, contracts and code need different units.
- Splitting tables or code blocks in the middle.
- Changing chunking without re-running your retrieval eval ([[20]]).

## Check yourself
??? question "What is the parent–child trick?"
    Search over small, precise chunks but send the model the larger section they belong to.

??? question "Why prepend the heading to each chunk?"
    It restores context the chunk lost when cut out, improving both embedding and the model's understanding.

## Related
[[03]] · [[05]] · [[15]]

# 05 · Embedding Models

## In one line
An embedding model turns each chunk (and each query) into a vector so that
passages with similar **meaning** end up near each other.

## Why it matters
The embedding model decides what "similar" means for your search. A weak or
mismatched model (wrong language, wrong domain) caps your retrieval quality
regardless of the vector database or the LLM.

## How it works
- Usually a transformer encoder trained with **contrastive learning**: pull
  matching (query, passage) pairs together, push others apart.
- Output size is the **dimension** (e.g. 384, 768, 1024, 1536, 3072) —
  bigger often means better quality but more storage ([[vector-databases:03]]).
- Some models need **prefixes** ("query: …", "passage: …") or separate
  query/document modes — read the model card.
- Choose with the MTEB leaderboard as a shortlist, then test on **your**
  queries.

Selection checklist: languages supported, max input length (chunks longer than
this are truncated!), dimension and cost, hosted vs self-hosted, licence.

## Try it
A tiny "embedding model": averaged word vectors. Real models are far better,
but the interface — text in, fixed-length vector out — is identical.

```python
import numpy as np

word_vecs = {"refund": [1, 0, 0], "money": [0.8, 0.2, 0], "back": [0.6, 0.1, 0],
             "ship": [0, 1, 0], "delivery": [0, 0.9, 0.1], "days": [0.1, 0.5, 0.2]}

def embed(text):
    vs = [word_vecs[w] for w in text.lower().split() if w in word_vecs]
    v = np.mean(vs, axis=0) if vs else np.zeros(3)
    return v / (np.linalg.norm(v) or 1)                    # normalise -> dot = cosine

chunks = ["refund money back", "delivery days ship"]
q = embed("money back")
print([round(float(embed(c) @ q), 2) for c in chunks])     # first chunk wins
```

## Pitfalls
- Re-embedding queries with a *different* model than documents.
- Silent truncation of long chunks beyond the model's input limit.
- Upgrading the embedding model without re-indexing everything.

## Check yourself
??? question "You switch embedding models. What must you do with the index?"
    Re-embed and re-index every chunk; old and new vectors are not comparable.

??? question "Why normalise vectors?"
    Then the dot product equals cosine similarity, which many indexes compute fastest.

## Related
[[generative-ai:07]] · [[vector-databases:02]] · [[06]]

# 06 · Vector Databases

## In one line
A vector database stores embeddings with their text and metadata and answers
"which stored vectors are closest to this query vector?" fast, even across
millions of items.

## Why it matters
It is the retrieval engine of RAG. Its choices — index type, filtering,
hybrid search support, scaling — decide latency, recall and operating cost.

## How it works
In a RAG pipeline you use a vector DB for:

1. **Upsert** chunk vectors with metadata (`doc_id`, `section`, `acl`, `date`).
2. **Query** with the question's vector, top-k, and optional metadata filter.
3. **Delete/update** when source documents change ([[vector-databases:13]]).

Options range from a library (FAISS) to an extension of your existing database
(pgvector) to dedicated services (Pinecone, Qdrant, Milvus, Weaviate, Chroma).
The full deep dive lives in the [Vector Databases track](../vector-databases/index.md).

Rule of thumb: under a few million chunks, **pgvector in the Postgres you
already run** is often the simplest choice; reach for a dedicated engine when
you need scale, advanced hybrid search or multi-tenancy features.

## Try it
A minimal in-memory vector store with the same three operations:

```python
import numpy as np

class TinyVectorStore:
    def __init__(self): self.ids, self.vecs, self.meta = [], [], []
    def upsert(self, id_, vec, meta):
        if id_ in self.ids:
            i = self.ids.index(id_); self.vecs[i], self.meta[i] = vec, meta
        else:
            self.ids.append(id_); self.vecs.append(vec); self.meta.append(meta)
    def query(self, vec, k=2, where=None):
        rows = [(float(np.dot(v, vec)), i, m) for i, v, m in zip(self.ids, self.vecs, self.meta)
                if not where or all(m.get(key) == val for key, val in where.items())]
        return sorted(rows, reverse=True)[:k]

db = TinyVectorStore()
db.upsert("a", np.array([1.0, 0.0]), {"lang": "en"})
db.upsert("b", np.array([0.7, 0.7]), {"lang": "de"})
db.upsert("c", np.array([0.0, 1.0]), {"lang": "en"})
print(db.query(np.array([0.9, 0.4]), k=2, where={"lang": "en"}))
```

## Pitfalls
- Picking a DB before measuring how many vectors and queries per second you
  actually have.
- Storing vectors without the chunk text or source ID — you cannot cite or debug.

## Check yourself
??? question "What three things should every stored record carry?"
    The vector, the chunk text (or a pointer to it), and metadata such as source ID.

??? question "When is pgvector a good default?"
    When you already run Postgres and have up to a few million vectors.

## Related
[[vector-databases:01]] · [[07]] · [[11]]

# 07 · Indexing

## In one line
Indexing is the offline process — and the data structure it builds — that
makes your chunks searchable: parse, chunk, embed, and organise vectors (and
keywords) for fast lookup, then keep it in sync with the sources.

## Why it matters
Retrieval can only find what was indexed, the way it was indexed. Stale,
duplicated or partially failed indexes are a top cause of "the bot says the old
price".

## How it works
An indexing job:

1. **Discover** changed sources (by modified date or content hash).
2. **Load + chunk** them ([[03]], [[04]]).
3. **Embed** in batches; retry on failures.
4. **Write** to the vector index (ANN structure like HNSW,
   [[vector-databases:07]]) and to a keyword index (BM25, [[10]]).
5. **Delete** chunks from removed or changed documents.
6. **Record** the index version: embedding model, chunker settings, date.

Incremental indexing via **content hashes** avoids re-embedding unchanged
documents — this can cut embedding cost dramatically.

## Try it

```python
import hashlib

def doc_hash(text): return hashlib.sha256(text.encode()).hexdigest()[:12]

previous = {"pricing.md": doc_hash("Pro is $20"), "faq.md": doc_hash("Ask us anything"),
            "old.md": doc_hash("Legacy plan")}
current_sources = {"pricing.md": "Pro is $25", "faq.md": "Ask us anything", "new.md": "Teams plan"}

to_embed = [d for d, t in current_sources.items() if previous.get(d) != doc_hash(t)]
to_delete = [d for d in previous if d not in current_sources or d in to_embed]
print("re-embed:", to_embed)      # pricing changed, new doc added
print("delete old chunks of:", to_delete)
```

## Pitfalls
- Adding new chunks without deleting the old versions — the model sees both prices.
- Not versioning the index, so you cannot tell which settings produced a result.

## Check yourself
??? question "Why delete chunks of a changed document before inserting new ones?"
    Otherwise old and new versions co-exist and retrieval may return the stale one.

??? question "What does content hashing save?"
    Re-embedding documents that have not changed.

## Related
[[06]] · [[vector-databases:13]] · [[vector-databases:07]]

# 08 · Similarity Search

## In one line
Similarity search finds the stored vectors closest to the query vector, using
a distance or similarity measure such as cosine similarity, dot product or
Euclidean distance.

## Why it matters
This is the "semantic" in semantic search: a question about "getting my money
back" can match a chunk about "refunds" with no shared words.

## How it works
- **Cosine similarity:** angle between vectors (ignores length). Most common
  for text.
- **Dot product:** equals cosine when vectors are normalised; fastest.
- **Euclidean (L2):** straight-line distance; ranking matches cosine for
  normalised vectors.

Use the metric your embedding model was trained for (stated in its model
card). Exact search compares the query to every vector (fine up to ~100k);
beyond that, use approximate nearest neighbour indexes ([[vector-databases:06]]).

## Try it

```python
import numpy as np

rng = np.random.default_rng(42)
corpus = rng.normal(size=(10_000, 64))
corpus /= np.linalg.norm(corpus, axis=1, keepdims=True)   # normalise once
query = corpus[123] + 0.1 * rng.normal(size=64)            # a noisy copy of item 123
query /= np.linalg.norm(query)

scores = corpus @ query                                     # cosine via dot product
top = np.argsort(-scores)[:3]
print(top.tolist(), scores[top].round(3).tolist())          # 123 comes first
```

## Pitfalls
- Mixing metrics (index built for L2, model meant for cosine) without normalising.
- Treating a similarity score as a calibrated confidence — 0.82 means
  different things for different models.

## Check yourself
??? question "When do cosine and dot product give the same ranking?"
    When all vectors are normalised to length 1.

??? question "Can you set one universal 'relevance' threshold like 0.8?"
    Not across models; thresholds must be tuned per model and dataset.

## Related
[[vector-databases:04]] · [[09]] · [[10]]

# 09 · Top-k Retrieval

## In one line
Top-k retrieval returns the **k** most similar chunks; choosing k trades recall
(finding the answer) against noise and cost in the prompt.

## Why it matters
k is a direct dial on quality and cost. Too small, the answer chunk is missed.
Too large, the model gets distracted and you pay for useless tokens.

## How it works
A common pattern is **retrieve wide, then narrow**:

1. Retrieve k = 20–100 candidates cheaply (vector and/or BM25).
2. Re-rank and keep the best 3–8 for the prompt ([[12]]).

Measure **recall@k** on a labelled set: for each question, is a correct chunk
in the top k? Plot recall@k for k = 1…50 and pick the knee of the curve.
Optionally add a **similarity threshold** so weak matches are dropped (and
"I don't know" becomes possible).

## Try it

```python
labelled = {                        # question -> id of the chunk that answers it
    "q1": "c7", "q2": "c2", "q3": "c9", "q4": "c1",
}
ranked = {                          # what your retriever returned, best first
    "q1": ["c7", "c3", "c1"], "q2": ["c5", "c2", "c8"],
    "q3": ["c4", "c6", "c1", "c9"], "q4": ["c2", "c3", "c5", "c6"],
}

def recall_at_k(k):
    hits = sum(labelled[q] in ranked[q][:k] for q in labelled)
    return hits, len(labelled)

for k in (1, 2, 4):
    h, n = recall_at_k(k)
    print(f"recall@{k} = {h}/{n}")
```

## Pitfalls
- Fixed k for every question — some need one fact, some need five.
- Never measuring recall@k, so you cannot tell whether a bad answer is a
  retrieval or a generation problem.

## Check yourself
??? question "recall@5 is 60% but recall@50 is 95%. What do you add?"
    A re-ranker: retrieve 50, re-rank, pass the top few.

??? question "Why might you set a similarity threshold?"
    To drop irrelevant chunks and let the system answer 'not found'.

## Related
[[12]] · [[20]] · [[vector-databases:15]]

# 10 · Hybrid Search (BM25)

## In one line
Hybrid search combines **keyword search (BM25)** with **vector search** and
merges the results, so you catch both exact terms and paraphrases.

## Why it matters
Embeddings are weak on exact strings: error codes, product SKUs, names, rare
jargon, numbers. BM25 is weak on paraphrases. Together they are reliably
better than either alone — hybrid is a near-default in production RAG.

## How it works
**BM25** scores a document for a query by summing, over query terms:
term frequency (with diminishing returns) × inverse document frequency (rare
words count more), normalised by document length.

**Fusion:** run both searches and merge. The simplest robust method is
**Reciprocal Rank Fusion (RRF)**: `score(d) = Σ 1 / (60 + rank_in_list(d))`.
It uses ranks, not raw scores, so you never have to calibrate BM25 scores
against cosine scores.

## Try it

```python
import math
from collections import Counter

docs = {"d1": "error E4012 printer offline restart spooler",
        "d2": "printer not working try turning it off and on",
        "d3": "billing refund policy thirty days"}

def bm25_rank(query, k1=1.5, b=0.75):
    toks = {d: t.split() for d, t in docs.items()}
    avg = sum(map(len, toks.values())) / len(toks)
    df = Counter(w for t in toks.values() for w in set(t))
    def score(d):
        tf, s = Counter(toks[d]), 0.0
        for w in query.split():
            idf = math.log(1 + (len(docs) - df[w] + 0.5) / (df[w] + 0.5))
            s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(toks[d]) / avg))
        return s
    return sorted(docs, key=score, reverse=True)

def rrf(*rankings, k=60):
    scores = Counter()
    for r in rankings:
        for rank, d in enumerate(r, 1):
            scores[d] += 1 / (k + rank)
    return [d for d, _ in scores.most_common()]

keyword = bm25_rank("E4012 printer")
semantic = ["d2", "d1", "d3"]         # pretend vector search preferred the paraphrase
print("bm25:", keyword, "| vector:", semantic, "| fused:", rrf(keyword, semantic))
# fused keeps the exact-code match d1 on top while d2 (the paraphrase) stays close behind
```

## Pitfalls
- Adding raw BM25 and cosine scores directly — different scales; use RRF or
  normalise first.
- Forgetting language-specific tokenisation for BM25 (stemming, compound words).

## Check yourself
??? question "Which retriever finds 'E4012' reliably?"
    BM25 — exact rare tokens get high IDF weight.

??? question "Why is RRF convenient?"
    It merges by rank, so you do not need comparable scores.

## Related
[[vector-databases:11]] · [[12]] · [[08]]

# 11 · Metadata Filtering

## In one line
Metadata filtering restricts retrieval to chunks whose attributes match
conditions — product, language, date, region, **user permissions** — before or
while doing similarity search.

## Why it matters
It fixes two big problems: **relevance** (don't answer an EU question with US
policy) and **security** (never retrieve documents the user may not see).
Permission filtering at retrieval time is mandatory in multi-user RAG.

## How it works
- Store attributes with each chunk at indexing time ([[03]]).
- At query time, build a filter from the user and the question:
  `{"region": "EU", "acl": {"$in": user.groups}, "updated": {"$gte": "2025-01-01"}}`.
- **Pre-filtering** applies the filter during the ANN search (accurate, needs
  index support). **Post-filtering** searches first and filters after (simple,
  but may return fewer than k results).
- Filters can be inferred from the question by an LLM ("self-query"), but
  permission filters must come from the **authenticated user**, never the LLM.

## Try it

```python
chunks = [
    {"text": "EU refunds: 14-day cooling-off period", "region": "EU", "acl": {"public"}},
    {"text": "US refunds: 30 days", "region": "US", "acl": {"public"}},
    {"text": "Internal: refund abuse thresholds", "region": "EU", "acl": {"staff"}},
]

def search(query, user_groups, region):
    allowed = [c for c in chunks if c["acl"] & user_groups and c["region"] == region]
    return [c["text"] for c in allowed if "refund" in c["text"].lower()]

print(search("refund rules", user_groups={"public"}, region="EU"))
print(search("refund rules", user_groups={"public", "staff"}, region="EU"))
```

## Pitfalls
- Letting the model choose the permission filter — a prompt injection could
  widen access.
- Post-filtering a top-5 result down to zero hits; over-fetch or pre-filter.

## Check yourself
??? question "Where must the ACL filter come from?"
    The authenticated user session, enforced in code.

??? question "Why can post-filtering return too few results?"
    The top-k may mostly fail the filter; nothing replaces them.

## Related
[[vector-databases:10]] · [[03]] · [[ai-agents:17]]

# 12 · Re-ranking

## In one line
A re-ranker takes the top 20–100 retrieved candidates and scores each one
**together with the query** using a stronger model, then keeps the best few.

## Why it matters
Re-ranking is often the single biggest quality boost after hybrid search. It is
the "retrieve wide, then narrow" step that lets you have high recall *and* a
short, precise context.

## How it works
- **Bi-encoder (retrieval):** query and documents are embedded separately —
  fast, but the model never sees them together.
- **Cross-encoder (re-ranking):** feeds `[query, document]` into one model
  that outputs a relevance score — much more accurate, too slow to run on the
  whole corpus, perfect for 50 candidates.
- **LLM re-rankers:** ask an LLM to score or order candidates; flexible,
  slower and pricier.

Cost: re-ranking 50 candidates adds tens to hundreds of milliseconds.

## Try it
A stand-in cross-encoder that looks at query and passage *together* (phrase
match + term overlap) — something a bi-encoder cannot do.

```python
def cross_score(query, passage):
    q, p = query.lower(), passage.lower()
    phrase_bonus = 2.0 if q in p else 0.0
    overlap = len(set(q.split()) & set(p.split())) / len(set(q.split()))
    return phrase_bonus + overlap

candidates = [
    "Reset the router by holding the button for 10 seconds",
    "To reset password open settings then security",
    "Password reset emails can take five minutes",
]
query = "reset password"
print(sorted(candidates, key=lambda c: -cross_score(query, c))[:2])
```

## Pitfalls
- Re-ranking too few candidates — it can only reorder what retrieval found.
- Skipping latency measurement; re-rankers add real time per query.

## Check yourself
??? question "Why not use a cross-encoder for the initial search?"
    It must score every (query, document) pair at query time — far too slow for a whole corpus.

??? question "What metric tells you re-ranking helped?"
    Precision/MRR/nDCG of the final top-k, and downstream answer quality ([[20]]).

## Related
[[09]] · [[10]] · [[20]]

# 13 · Query Rewriting

## In one line
Query rewriting transforms the user's question into one or more queries that
retrieve better — expanding, clarifying, splitting or translating it.

## Why it matters
Users write "and for the pro one?" or "why broke after update". Raw questions
like that retrieve poorly. Rewriting is cheap and often fixes recall without
touching the index.

## How it works
Techniques:

- **Conversational rewrite:** resolve pronouns using chat history →
  "What is the price of the Pro plan?"
- **Expansion / multi-query:** generate 3–5 variants, search each, merge with
  RRF ([[10]]).
- **Decomposition:** split a compound question into sub-questions ([[17]]).
- **Step-back:** ask a more general question first for background.
- **HyDE:** have the LLM write a hypothetical answer and embed *that* — it
  often sits closer to real answer passages than the question does.

## Try it
A rule-based conversational rewrite; in production an LLM does this with a
short prompt.

```python
def rewrite(question, history):
    last_topic = next((t for t in reversed(history) if t.startswith("topic:")), None)
    if last_topic and any(w in question.lower().split() for w in ("it", "that", "one")):
        topic = last_topic.split(":", 1)[1].strip()
        question = f"{question} (about {topic})"
    synonyms = {"broke": "error failure", "price": "price cost pricing"}
    extra = " ".join(v for k, v in synonyms.items() if k in question.lower())
    return [question] + ([f"{question} {extra}"] if extra else [])

print(rewrite("What is the price of that one?", ["topic: Pro plan"]))
```

Prompt you could use with an LLM:
*"Rewrite the last user message as a standalone search query using the
conversation. Output only the query."*

## Pitfalls
- Rewrites that drift from the user's intent — log and evaluate them.
- Adding an extra LLM call per query without checking the latency budget.

## Check yourself
??? question "What does HyDE embed?"
    A hypothetical answer generated by the LLM, instead of the raw question.

??? question "Why does conversational rewriting matter for follow-ups?"
    Follow-ups like 'what about it?' contain no searchable content on their own.

## Related
[[17]] · [[10]] · [[prompt-engineering:13]]

# 14 · Prompt Augmentation

## In one line
Prompt augmentation is how you insert retrieved chunks into the prompt —
ordering, labelling and instructing — so the model actually uses them and
cites them.

## Why it matters
The same retrieved chunks can yield a great or a terrible answer depending on
how they are presented. Clear source labels and rules ("answer only from the
context") are what turn retrieval into grounded answers.

## How it works
A solid RAG prompt has:

1. **Role and rules** — answer from the sources; say "I don't know" if absent;
   cite like `[S2]`.
2. **Sources block** with clear delimiters and IDs; include title/date
   metadata.
3. **The question** — usually *after* the sources (models tend to follow
   instructions near the end of long prompts better).
4. **Output format** — length, citation style, language.

Order matters: put the most relevant chunks first (or first and last, to
avoid "lost in the middle").

## Try it

```python
def build_rag_prompt(question, chunks):
    sources = "\n\n".join(
        f'<source id="S{i}" title="{c["title"]}" updated="{c["date"]}">\n{c["text"]}\n</source>'
        for i, c in enumerate(chunks, 1))
    return (
        "You answer questions using ONLY the sources below.\n"
        "- Cite every claim like [S1].\n"
        "- If the sources do not contain the answer, reply: I don't know based on the provided documents.\n\n"
        f"<sources>\n{sources}\n</sources>\n\nQuestion: {question}\nAnswer:")

print(build_rag_prompt("How long do refunds take?",
      [{"title": "Refund policy", "date": "2025-03-01", "text": "Refunds are processed in 5-7 business days."}]))
```

## Pitfalls
- No "I don't know" path — the model will improvise.
- Chunks without IDs, so citations cannot be checked.
- Instructions buried before 20k tokens of context.

## Check yourself
??? question "Why give each source an ID?"
    So the model can cite and you can programmatically verify citations.

??? question "Where should the question go in a long RAG prompt?"
    Typically after the sources, near the end.

## Related
[[16]] · [[prompt-engineering:09]] · [[15]]

# 15 · Context Window Mgmt

## In one line
Context window management decides **what goes into the limited prompt budget**
— how many chunks, how long, how much chat history — and what gets trimmed,
compressed or summarised.

## Why it matters
Even with huge windows, stuffing more text raises cost and latency and can
lower accuracy. A token budget keeps answers fast, cheap and focused.

## How it works
Allocate a budget, e.g. for a 32k window:

| Part | Budget |
|---|---|
| System + instructions | 1k |
| Conversation summary + last turns | 3k |
| Retrieved context | 8k |
| Output reserve | 2k |

Techniques to stay within it:

- **Dedupe** near-identical chunks.
- **Compress**: extract only relevant sentences from each chunk.
- **Summarise** older chat turns.
- **Parent–child** retrieval to send whole sections only when needed ([[04]]).
- Prefer **fewer, better** chunks after re-ranking ([[12]]).

## Try it

```python
def pack(chunks, budget_tokens, est=lambda t: len(t) // 4 + 1):
    picked, used, seen = [], 0, set()
    for c in sorted(chunks, key=lambda c: -c["score"]):
        key = c["text"][:40]                      # crude near-duplicate check
        cost = est(c["text"])
        if key in seen or used + cost > budget_tokens:
            continue
        picked.append(c["id"]); used += cost; seen.add(key)
    return picked, used

chunks = [{"id": "a", "score": .9, "text": "Refunds take 5-7 days. " * 20},
          {"id": "b", "score": .8, "text": "Refunds take 5-7 days. " * 20},   # duplicate
          {"id": "c", "score": .7, "text": "Exchanges are free within 30 days. " * 10},
          {"id": "d", "score": .2, "text": "Company history... " * 200}]
print(pack(chunks, budget_tokens=250))
```

## Pitfalls
- Truncating mid-chunk so the key sentence is cut.
- Unbounded chat history quietly crowding out retrieved context.

## Check yourself
??? question "Why reserve output tokens in the budget?"
    Input plus output must fit; without a reserve the answer gets cut off.

??? question "Name two ways to shrink context without losing the answer."
    Dedupe, sentence-level compression, summarising history, re-ranking to fewer chunks.

## Related
[[generative-ai:12]] · [[llms:10]] · [[prompt-engineering:20]]

# 16 · Citations and Grounding

## In one line
**Grounding** means every claim in the answer is supported by the retrieved
sources; **citations** point to the exact sources so users (and code) can
verify it.

## Why it matters
Citations turn "trust me" into "check me". They increase user trust, make
errors visible and let you automatically measure **faithfulness** — the
fraction of claims backed by sources.

## How it works
1. Give sources IDs in the prompt ([[14]]).
2. Require a citation after each claim: "…5–7 business days [S1]."
3. **Validate** after generation: every cited ID exists; every sentence has a
   citation; each cited source actually supports the sentence (LLM judge or
   entailment model).
4. Show citations in the UI as links to the source and section.

Some model APIs support citations natively (returning exact source spans) —
use them when available.

## Try it

```python
import re

sources = {"S1": "Refunds are processed in 5-7 business days.",
           "S2": "Exchanges are free within 30 days."}
answer = "Refunds take 5-7 business days [S1]. Exchanges cost nothing [S2]. Shipping is free [S3]."

def check_citations(answer, sources):
    report = []
    for sent in re.split(r"(?<=\])\s+|(?<=\.)\s+", answer):
        if not sent.strip():
            continue
        ids = re.findall(r"\[(S\d+)\]", sent)
        if not ids:
            report.append(("NO CITATION", sent))
        for i in ids:
            report.append(("ok" if i in sources else "UNKNOWN SOURCE", f"{i}: {sent}"))
    return report

for status, detail in check_citations(answer, sources):
    print(status, "|", detail)
```

The fabricated `[S3]` is caught mechanically. Checking that S2 really
*supports* "cost nothing" needs a semantic judge.

## Pitfalls
- Accepting citations without verifying them — models can cite the wrong source.
- Citing a whole document instead of a section, making verification painful.

## Check yourself
??? question "What is faithfulness?"
    The share of answer claims supported by the provided sources.

??? question "What can be checked with plain code, without an LLM?"
    That every sentence has a citation and that every cited ID exists.

## Related
[[20]] · [[generative-ai:13]] · [[14]]

# 17 · Multi-hop RAG

## In one line
Multi-hop RAG answers questions that need **several retrieval steps**, where
what you search for next depends on what you found first.

## Why it matters
"Who manages the team that owns the payments service?" needs two facts from two
documents: payments → owned by Team Atlas; Team Atlas → managed by Priya.
Single-shot retrieval on the full question usually finds only one of them.

## How it works
Two main patterns:

- **Decompose first:** an LLM splits the question into ordered sub-questions;
  answer each with retrieval; feed earlier answers into later queries.
- **Iterative retrieval:** retrieve → reason → decide the next query → repeat
  until the answer is complete (an agent loop, [[19]]).

```mermaid
flowchart LR
  Q[Who manages the team that owns payments?] --> H1[Search: owner of payments service]
  H1 --> A1[Team Atlas]
  A1 --> H2[Search: manager of Team Atlas]
  H2 --> A2[Priya]
  A2 --> F[Answer: Priya, citing both docs]
```

## Try it

```python
kb = {
    "services.md": "The payments service is owned by Team Atlas.",
    "teams.md": "Team Atlas is managed by Priya. Team Borealis is managed by Omar.",
}

def search(q):
    words = set(q.lower().split())
    return max(kb.items(), key=lambda kv: len(words & set(kv[1].lower().rstrip(".").split())))

hop1_doc, hop1 = search("owned payments service team")
team = hop1.split("owned by ")[1].rstrip(".")          # an LLM would extract this
hop2_doc, hop2 = search(f"{team} managed by")
manager = hop2.split(f"{team} is managed by ")[1].split(".")[0]
print(f"{manager} [{hop1_doc}, {hop2_doc}]")
```

## Pitfalls
- Errors compound: a wrong first hop guarantees a wrong answer — log each hop.
- Unbounded loops; cap the number of hops.

## Check yourself
??? question "Why does single-shot retrieval fail on multi-hop questions?"
    The second fact's document does not mention the original question's terms.

??? question "What should you always cap in iterative retrieval?"
    The number of hops (and total tokens/time).

## Related
[[13]] · [[18]] · [[19]]

# 18 · GraphRAG

## In one line
GraphRAG builds a **knowledge graph** of entities and relationships from your
documents and retrieves over that graph (often plus community summaries),
instead of — or in addition to — plain text chunks.

## Why it matters
Chunk retrieval struggles with questions that connect many documents ("how are
these vendors related?") or ask about the whole corpus ("what are the main
themes across 5,000 tickets?"). Graphs make relationships explicit and
traversable.

## How it works
1. **Extract** entities and relations from chunks with an LLM:
   `(Team Atlas) -[OWNS]-> (payments service)`.
2. **Build the graph**; merge duplicate entities.
3. **Cluster** into communities and pre-write summaries of each (the
   Microsoft GraphRAG approach), enabling "global" questions.
4. **Query:** find entities in the question, traverse neighbours (local
   search) or use community summaries (global search), and pass the resulting
   facts + source chunks to the LLM.

Trade-offs: much higher indexing cost (LLM calls per chunk), extraction
errors, more moving parts. Use it when relationships are the point.

## Try it

```python
from collections import defaultdict, deque

triples = [("payments-service", "owned_by", "Team Atlas"),
           ("Team Atlas", "managed_by", "Priya"),
           ("payments-service", "depends_on", "ledger-db"),
           ("ledger-db", "owned_by", "Team Borealis")]
graph = defaultdict(list)
for s, r, o in triples:
    graph[s].append((r, o)); graph[o].append((f"inverse:{r}", s))

def neighbourhood(entity, depth=2):
    seen, q, facts = {entity}, deque([(entity, 0)]), []
    while q:
        node, d = q.popleft()
        if d == depth: continue
        for rel, other in graph[node]:
            if not rel.startswith("inverse"):
                facts.append(f"{node} {rel} {other}")
            if other not in seen:
                seen.add(other); q.append((other, d + 1))
    return facts

for f in neighbourhood("payments-service"): print(f)
```

Those facts become the context for questions like "who should I page if the
payments ledger breaks?".

## Pitfalls
- Building a graph for questions plain hybrid RAG already answers well.
- Trusting LLM-extracted triples without spot-checking quality.

## Check yourself
??? question "What kind of question is GraphRAG especially good at?"
    Relationship questions spanning documents and corpus-wide 'global' questions.

??? question "What is the main cost of GraphRAG?"
    LLM extraction over every chunk at indexing time, plus graph maintenance.

## Related
[[17]] · [[19]] · [[02]]

# 19 · Agentic RAG

## In one line
Agentic RAG gives an LLM agent **retrieval as a tool**: the model decides
whether to search, what to search, which source to use, and when it has enough
to answer.

## Why it matters
Fixed pipelines retrieve once for every question. Real questions vary: some
need no retrieval, some need three searches across different systems (docs,
SQL, web). Agentic RAG adapts — at the cost of more latency, tokens and
unpredictability.

## How it works
```mermaid
flowchart TB
  U[Question] --> A{Agent: what do I need?}
  A -- docs --> T1[search_docs tool]
  A -- numbers --> T2[sql_query tool]
  A -- enough info --> F[Answer with citations]
  T1 --> A
  T2 --> A
```

Typical tools: `search_docs(query, filters)`, `read_document(id)`,
`run_sql(query)`, `web_search(query)`. The agent loop is described in
[[ai-agents:02]]. Add guardrails: max steps, a token budget, and a requirement
to cite.

## Try it
A scripted "agent" deciding between tools by question type — in production
the LLM makes this choice through tool calling ([[ai-agents:04]]).

```python
def search_docs(q): return "[policy.md] Annual plans can be refunded within 14 days."
def run_sql(q): return "[orders] customer 42 has 3 orders this year"

TOOLS = {"search_docs": search_docs, "run_sql": run_sql}

def agent(question, max_steps=3):
    notes = []
    for _ in range(max_steps):
        if "how many" in question.lower() and not any("[orders]" in n for n in notes):
            notes.append(TOOLS["run_sql"](question)); continue
        if "refund" in question.lower() and not any("policy" in n for n in notes):
            notes.append(TOOLS["search_docs"](question)); continue
        break
    return notes

print(agent("How many orders does customer 42 have, and can they get a refund?"))
```

## Pitfalls
- Using an agent where a fixed pipeline is enough — slower and harder to test.
- No step limit; agents can loop on unhelpful searches.

## Check yourself
??? question "What decision does an agentic RAG system hand to the model?"
    Whether, what, where and how many times to retrieve.

??? question "Name two guardrails for agentic RAG."
    Maximum steps, token/time budget, required citations, allow-listed tools.

## Related
[[ai-agents:01]] · [[17]] · [[ai-agents:20]]

# 20 · RAG Evaluation

## In one line
RAG evaluation measures the **retriever** (did we fetch the right chunks?) and
the **generator** (is the answer correct, grounded and relevant?) separately,
on a fixed set of questions.

## Why it matters
Every RAG change — chunk size, embedding model, k, re-ranker, prompt — can
help one thing and hurt another. Only an eval set tells you which. Splitting
retrieval and generation metrics tells you *where* to fix.

## How it works

| Layer | Metric | Question it answers |
|---|---|---|
| Retrieval | **recall@k** | Is a correct chunk in the top k? |
| Retrieval | **MRR** | How high is the first correct chunk? (1/rank) |
| Retrieval | **nDCG** | Are the most relevant chunks near the top? |
| Generation | **faithfulness** | Is every claim supported by retrieved context? |
| Generation | **answer relevance** | Does it address the question? |
| Generation | **correctness** | Does it match the reference answer? |

Build the set: 50–200 real questions, each with the ID of the chunk(s) that
answer it and a reference answer. Include unanswerable questions to test "I
don't know". Tools like Ragas, DeepEval or TruLens automate LLM-judge metrics;
validate judges against a few human labels.

## Try it

```python
def mrr(results):  # results: list of (ranked_ids, correct_id)
    total = 0.0
    for ranked, correct in results:
        total += next((1 / r for r, d in enumerate(ranked, 1) if d == correct), 0.0)
    return total / len(results)

runs = {
    "vector only": [(["c3", "c1"], "c1"), (["c9", "c2", "c5"], "c5"), (["c4"], "c4")],
    "hybrid + rerank": [(["c1", "c3"], "c1"), (["c5", "c9"], "c5"), (["c4"], "c4")],
}
for name, res in runs.items():
    print(f"{name}: MRR={mrr(res):.2f}")
```

## Pitfalls
- Judging only end answers — you cannot tell retrieval failures from generation failures.
- An eval set the team wrote while looking at the documents (too easy);
  use real user questions.
- No unanswerable questions, so hallucinated answers are never penalised.

## Check yourself
??? question "Retrieval recall is 95% but correctness is 60%. Where do you look?"
    Generation: the prompt, context packing, or the model.

??? question "Why include unanswerable questions?"
    To measure whether the system correctly says it does not know.

## Related
[[generative-ai:19]] · [[09]] · [[16]]
