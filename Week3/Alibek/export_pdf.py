import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import nbformat
from bs4 import BeautifulSoup
from nbconvert import HTMLExporter
from pygments.formatters import HtmlFormatter


STYLE = """
@page { size: A4; margin: 14mm 12mm; }
html, body { margin: 0; padding: 0; color: #202124; font-family: Arial, sans-serif; }
body { font-size: 10pt; line-height: 1.4; }
h1 { font-size: 21pt; line-height: 1.2; margin: 0 0 12pt; }
h2 { font-size: 15pt; margin: 18pt 0 8pt; }
h3 { font-size: 12pt; margin: 12pt 0 6pt; }
h1, h2, h3 { break-after: avoid; }
p, ul, ol { margin: 5pt 0 9pt; }
li { margin: 3pt 0; }
pre { white-space: pre-wrap !important; overflow-wrap: anywhere !important;
      word-break: break-word; font: 8pt/1.35 Menlo, Consolas, monospace;
      margin: 6pt 0; padding: 8pt; background: #f4f5f7; border: 1px solid #e0e3e7; }
code { font-family: Menlo, Consolas, monospace; font-size: 0.88em;
       overflow-wrap: anywhere; }
pre code { font-size: inherit; }
.prompt, .anchor-link { display: none; }
.input, .output, .output_area, .output_subarea, .text_cell_render {
    width: auto !important; max-width: 100% !important; overflow: visible !important;
    margin-left: 0 !important; padding-left: 0 !important; }
.cell { margin-bottom: 8pt; }
table { border-collapse: collapse; width: 100%; table-layout: fixed;
        font-size: 8pt; line-height: 1.3; margin: 7pt 0 12pt; }
th, td { border-bottom: 1px solid #e0e3e7; padding: 5pt 3pt;
         white-space: normal !important; overflow-wrap: anywhere; vertical-align: top; }
thead { display: table-header-group; }
thead th { background: #eef1f5; text-align: center; }
tbody th { text-align: left; }
tbody td { text-align: center; }
tbody tr:nth-child(even) { background: #f8f9fa; }
tr { break-inside: avoid; }
img { display: block; max-width: 100% !important; max-height: 230mm;
      width: auto; height: auto; margin: 8pt auto; object-fit: contain; }
.output_png { break-inside: avoid; }
a { color: inherit; text-decoration: none; }
"""


def notebook_html(path):
    notebook = nbformat.read(path, as_version=4)
    for cell in notebook.cells:
        for output in cell.get("outputs", []):
            data = output.get("data", {})
            if "sk-top-container" in data.get("text/html", ""):
                data.pop("text/html")
    exporter = HTMLExporter(
        template_name="basic", exclude_input_prompt=True, exclude_output_prompt=True,
        embed_images=True,
    )
    body, _ = exporter.from_notebook_node(notebook)
    soup = BeautifulSoup(body, "html.parser")
    for tag in soup.find_all(["script", "link"]):
        tag.decompose()
    for table in soup.select("table.dataframe"):
        row = table.select_one("tbody tr")
        if row is None:
            continue
        count = sum(int(cell.get("colspan", 1)) for cell in row.find_all(["th", "td"], recursive=False))
        if count < 2:
            continue
        widths = [24] + [76 / (count - 1)] * (count - 1)
        if "Best parameters" in table.get_text() and count == 7:
            widths = [16, 32, 13, 13, 8, 10, 8]
        colgroup = soup.new_tag("colgroup")
        for width in widths:
            col = soup.new_tag("col")
            col["style"] = f"width: {width}%"
            colgroup.append(col)
        table.insert(0, colgroup)
    syntax = HtmlFormatter().get_style_defs(".highlight")
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f"<title>{path.stem}</title><style>{STYLE}{syntax}</style></head>"
        f"<body>{soup}</body></html>"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", nargs="?", type=Path,
                        default=Path(__file__).resolve().parent.parent / "Team19_Week3_Modelling.ipynb")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--chrome")
    args = parser.parse_args()
    source = args.source.resolve()
    output = (args.output or source.with_suffix(".pdf")).resolve()
    candidates = [args.chrome, shutil.which("google-chrome"), shutil.which("chromium"),
                  shutil.which("chromium-browser"), shutil.which("chrome"),
                  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]
    chrome = next((item for item in candidates if item and Path(item).is_file()), None)
    if chrome is None:
        raise RuntimeError("Chrome or Chromium is required; pass its path with --chrome")
    html = notebook_html(source) if source.suffix == ".ipynb" else source.read_text()
    with tempfile.TemporaryDirectory(prefix="team19-pdf-") as directory:
        root = Path(directory)
        page = root / "document.html"
        page.write_text(html)
        command = [chrome, "--headless", "--disable-gpu", "--no-first-run",
                   "--disable-background-networking", "--disable-extensions",
                   "--no-pdf-header-footer", "--virtual-time-budget=1500",
                   f"--user-data-dir={root / 'profile'}", f"--print-to-pdf={output}",
                   page.as_uri()]
        result = subprocess.run(command, capture_output=True, text=True, timeout=90)
        if result.returncode or not output.is_file():
            raise RuntimeError(result.stderr[-3000:])
    print(output)


if __name__ == "__main__":
    main()
