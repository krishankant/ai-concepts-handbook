# AI Concepts Handbook

**140 concepts, one tutorial each** — Generative AI, RAG, AI Agents, MCP, LLMs,
Vector Databases and Prompt Engineering.

📖 **Read it:** https://krishankant.github.io/ai-concepts-handbook/

Every concept page has the same shape: *in one line → why it matters → how it
works → try it (runnable code) → pitfalls → check yourself → related*.

## How it's built

- `src/NN-<track>.md` — one source file per track; each `# NN · Title`
  heading becomes its own page. `[[NN]]` / `[[track:NN]]` are cross-links,
  resolved (and validated) at build time.
- `tools/build_pages.py` — splits sources into `docs/` and writes the nav.
- `tools/check_snippets.py` — **runs every Python sample**; CI refuses to
  deploy if one fails. MCP samples are tested against the `mcp` 2.x SDK.

```bash
python3 tools/build_pages.py
uv run --with numpy --with "mcp>=2.3,<3" python tools/check_snippets.py
uv run --with "mkdocs>=1.6,<2" --with "mkdocs-material>=9.5,<10" mkdocs serve -f mkdocs.gen.yml
```

## Credit

The 7 × 20 concept checklist comes from a short reel by creator
*nishayadav.io* ("Understand these concepts to master …"). The explanations,
examples and code here are original.
