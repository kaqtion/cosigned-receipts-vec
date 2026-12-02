"""Turn a Markdown note into an A4 PDF in the style of the earlier supervisor PDFs.

Markdown -> HTML (the same stylesheet as docs/step1-followup.html) -> PDF printed by Edge headless.

Usage: python tools/md_to_pdf.py docs/step2-analysis-plan.md docs/VeriSched-VEC-Step2-analysis-plan.pdf
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import markdown

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
STYLE = """body{font-family:'Segoe UI',Arial,sans-serif;font-size:10.5pt;line-height:1.4;color:#111;max-width:180mm;margin:auto}
h1{font-size:16pt;border-bottom:2px solid #163f8f;padding-bottom:4px;color:#0c1420}
h2{font-size:12.5pt;color:#163f8f;margin:14px 0 6px}
table{border-collapse:collapse;width:100%;font-size:9pt;margin:6px 0;page-break-inside:avoid}
th,td{border:1px solid #c9d1db;padding:3px 6px;vertical-align:top;text-align:left}th{background:#e8eef8}
h1{page-break-before:always}h1:first-of-type{page-break-before:auto}
@page{size:A4;margin:14mm}"""


def main() -> int:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    text = src.read_text(encoding="utf-8")
    title = next((l[2:].strip() for l in text.splitlines() if l.startswith("# ")), src.stem)
    # Python-Markdown nests lists only at 4-space indents; the notes use 2.
    text = re.sub(r"^((?:  )+)(?=[-*] |\d+\. )", lambda m: m.group(1) * 2, text, flags=re.M)
    body = markdown.markdown(text, extensions=["tables"])
    html = out.with_suffix(".html")
    html.write_text(f"<!doctype html><meta charset='utf-8'><title>{title}</title>"
                    f"<style>{STYLE}</style>{body}", encoding="utf-8")
    subprocess.run([EDGE, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={out.resolve()}", html.resolve().as_uri()], check=True,
                   capture_output=True)
    html.unlink()
    print(f"wrote {out} ({out.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
