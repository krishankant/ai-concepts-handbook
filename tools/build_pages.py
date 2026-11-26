"""Split each track source in src/ into one page per concept under docs/.

Track source format (src/NN-<slug>.md):

    ---
    title: Generative AI
    slug: generative-ai
    blurb: one line for the home page
    ---
    intro markdown (becomes the track's index page)
    # 01 · What is Generative AI
    concept body...
    # 02 · Generative vs Discrim.
    ...

Cross-links: write [[NN]] for a concept in the same track or [[slug:NN]] for
another track. They become proper relative links titled with the concept name.
An unknown reference fails the build.
"""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC, DOCS = ROOT / "src", ROOT / "docs"
HEAD = re.compile(r"^# (\d\d) · (.+)$", re.M)
REF = re.compile(r"\[\[(?:([a-z-]+):)?(\d\d)\]\]")


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def parse(path: Path) -> dict:
    text = path.read_text()
    m = re.match(r"---\n(.*?)\n---\n", text, re.S)
    if not m:
        sys.exit(f"{path.name}: missing front matter")
    meta = dict(line.split(": ", 1) for line in m.group(1).splitlines())
    body = text[m.end():]
    heads = list(HEAD.finditer(body))
    intro = body[: heads[0].start()] if heads else body
    concepts = []
    for i, h in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(body)
        num, title = h.group(1), h.group(2).strip()
        concepts.append({"num": num, "title": title,
                         "file": f"{num}-{slugify(title)}.md",
                         "body": body[h.end():end].strip()})
    nums = [c["num"] for c in concepts]
    if nums != [f"{i:02d}" for i in range(1, len(nums) + 1)]:
        sys.exit(f"{path.name}: concept numbers not sequential: {nums}")
    return {**meta, "order": path.name[:2], "intro": intro.strip(), "concepts": concepts}


def main() -> None:
    tracks = [parse(p) for p in sorted(SRC.glob("[0-9][0-9]-*.md"))]
    by_slug = {t["slug"]: t for t in tracks}

    def resolve(text: str, here: dict, in_track: bool) -> str:
        def sub(m: re.Match) -> str:
            slug, num = m.group(1) or here["slug"], m.group(2)
            t = by_slug.get(slug)
            hit = t and next((c for c in t["concepts"] if c["num"] == num), None)
            if not hit:
                sys.exit(f"{here['slug']}: unknown reference {m.group(0)}")
            if not in_track:
                prefix = f"{slug}/"
            elif slug == here["slug"]:
                prefix = ""
            else:
                prefix = f"../{slug}/"
            return f"[{hit['title']}]({prefix}{hit['file']})"
        return REF.sub(sub, text)

    if DOCS.exists():
        shutil.rmtree(DOCS)
    DOCS.mkdir()
    for extra in ("stylesheets",):
        if (SRC / extra).exists():
            shutil.copytree(SRC / extra, DOCS / extra)

    total = 0
    for t in tracks:
        d = DOCS / t["slug"]
        d.mkdir()
        rows = "\n".join(f"| {c['num']} | [{c['title']}]({c['file']}) |" for c in t["concepts"])
        (d / "index.md").write_text(
            f"# {t['title']}\n\n{resolve(t['intro'], t, True)}\n\n"
            f"## The {len(t['concepts'])} concepts\n\n| # | Concept |\n|---|---|\n{rows}\n")
        for c in t["concepts"]:
            crumb = f"*Track {int(t['order'])} · [{t['title']}](index.md) · concept {c['num']} of {len(t['concepts']):02d}*"
            (d / c["file"]).write_text(f"# {c['title']}\n\n{crumb}\n\n{resolve(c['body'], t, True)}\n")
            total += 1

    home = (SRC / "index.md").read_text()
    cards = "\n".join(
        f"-   **[{t['order']} · {t['title']}]({t['slug']}/index.md)**\n\n    ---\n\n    {t.get('blurb', '')}\n"
        for t in tracks)
    home = home.replace("<!-- TRACKS -->", f'<div class="grid cards" markdown>\n\n{cards}\n</div>')
    (DOCS / "index.md").write_text(resolve(home, {"slug": "_home"}, False))
    # explicit nav in reel order (MkDocs would otherwise sort tracks alphabetically)
    import json
    lines = ["INHERIT: mkdocs.yml", "nav:", "  - Home: index.md"]
    for t in tracks:
        lines.append(f"  - {json.dumps(t['order'] + ' · ' + t['title'], ensure_ascii=False)}:")
        lines.append(f"      - {t['slug']}/index.md")
        lines += [f"      - {json.dumps(c['num'] + ' · ' + c['title'], ensure_ascii=False)}: {t['slug']}/{c['file']}"
                  for c in t["concepts"]]
    (ROOT / "mkdocs.gen.yml").write_text("\n".join(lines) + "\n")
    print(f"built {len(tracks)} tracks, {total} concept pages")


if __name__ == "__main__":
    main()
