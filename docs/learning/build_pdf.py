"""Render the learning guide (Markdown) to PDF: Markdown -> styled HTML -> headless Chrome/Edge "print to PDF".

    python docs/learning/build_pdf.py            # writes docs/learning/mlops_learning_guide.pdf

Needs the `markdown` package and Chrome or Edge. The browser does the layout, so tables, code blocks and
box-drawing diagrams come out as they look in a browser.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import markdown

HERE = Path(__file__).parent
SRC, HTML, PDF = HERE / "mlops_learning_guide.md", HERE / "mlops_learning_guide.html", HERE / "mlops_learning_guide.pdf"

CSS = """
@page { size: A4; margin: 18mm 16mm 18mm 16mm; }
body { font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; font-size: 10.5pt; line-height: 1.45;
       color: #1d1d1f; }
h1 { font-size: 24pt; color: #0b3d63; border-bottom: 3px solid #0b3d63; padding-bottom: 6px; margin-top: 0; }
h2 { font-size: 15pt; color: #0b3d63; border-bottom: 1px solid #c9d6e3; padding-bottom: 3px; margin-top: 22px;
     break-after: avoid; }
h3 { font-size: 11.5pt; color: #134f80; margin: 14px 0 4px; break-after: avoid; }
p, li { orphans: 3; widows: 3; }
strong { color: #0b2a44; }
code { font-family: Consolas, "Cascadia Mono", monospace; font-size: 9pt; background: #f1f4f7;
       padding: 0 3px; border-radius: 3px; }
pre { background: #f6f8fa; border: 1px solid #dde3ea; border-radius: 4px; padding: 8px 10px;
      font-size: 7.6pt; line-height: 1.25; overflow: hidden; break-inside: avoid; }
pre code { background: none; padding: 0; font-size: inherit; }
table { border-collapse: collapse; width: 100%; margin: 8px 0 12px; font-size: 9.3pt; break-inside: avoid; }
th { background: #0b3d63; color: white; text-align: left; padding: 4px 6px; }
td { border-bottom: 1px solid #dde3ea; padding: 4px 6px; vertical-align: top; }
tr:nth-child(even) td { background: #f7f9fb; }
hr { border: none; border-top: 1px solid #c9d6e3; margin: 18px 0; }
h2 { break-before: auto; }
"""


def browser() -> str:
    for c in (shutil.which("chrome"), shutil.which("msedge"),
              r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              "/usr/bin/chromium", "/usr/bin/google-chrome"):
        if c and Path(c).exists():
            return c
    sys.exit("build_pdf: Chrome or Edge not found")


def main() -> None:
    body = markdown.markdown(SRC.read_text(encoding="utf-8"), extensions=["tables", "fenced_code", "sane_lists"])
    HTML.write_text(f"<!doctype html><html><head><meta charset='utf-8'><title>MLOps in Practice</title>"
                    f"<style>{CSS}</style></head><body>{body}</body></html>", encoding="utf-8")
    subprocess.run([browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={PDF.resolve()}", HTML.resolve().as_uri()],
                   check=True, capture_output=True, timeout=120)
    HTML.unlink()
    print(f"wrote {PDF} ({PDF.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
