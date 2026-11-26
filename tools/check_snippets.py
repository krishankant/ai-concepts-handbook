"""Run every ```python block in src/*.md so no sample ships untested.

A block whose first line is `# illustrative` is only compiled, not run
(for fragments that call a paid API or need a live server).
Blocks run as a module named "__snippet__", so `if __name__ == "__main__":`
sections (e.g. starting a server) are skipped but still compiled.

Run:  uv run --with numpy --with "mcp>=1.2" python tools/check_snippets.py
"""
from __future__ import annotations

import contextlib
import io
import re
import runpy
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BLOCK = re.compile(r"^```python[^\n]*\n(.*?)^```", re.M | re.S)

ok = failed = compiled = 0
for src in sorted((ROOT / "src").glob("*.md")):
    for i, m in enumerate(BLOCK.finditer(src.read_text()), 1):
        code = m.group(1)
        line = src.read_text()[: m.start()].count("\n") + 1
        where = f"{src.name}:{line}"
        try:
            compile(code, where, "exec")
        except SyntaxError as e:
            failed += 1
            print(f"FAIL {where}: {e}")
            continue
        if code.lstrip().startswith("# illustrative"):
            compiled += 1
            continue
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "snippet.py"
            f.write_text(code)
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    runpy.run_path(str(f), run_name="__snippet__")
                ok += 1
                if "--show" in sys.argv:
                    print(f"--- {where}\n{buf.getvalue().rstrip()}")
            except Exception:
                failed += 1
                print(f"FAIL {where}\n{traceback.format_exc(limit=2)}")

print(f"ran {ok} ok, {compiled} compile-only, {failed} failed")
sys.exit(1 if failed else 0)
