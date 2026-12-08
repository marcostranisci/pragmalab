"""Write one TEI file per sentence of a disagreement CSV, for re-annotation.

Each file shows only the sentence, in a <p> whose xml:id is the message_id,
styled like the files in tei/; the annotated spans (markdown **bold** in the CSV)
become <hi rend="bold">. Rows with the same (message_id, sentence) share one
file, which bolds the spans of all of them; index.csv maps files to CSV rows.
Rows whose message_id is not a model reply (e.g. "item174/would_you_moderate",
a span selected across the user prompt and the reply) are skipped.

Usage:
    python annotation/make_resolution_tei.py [csv] [out_dir]
    (defaults: annotation/disagreement_label.csv, tei_resolution/causal/label)
"""
import csv
import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]

TEMPLATE = """<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <teiHeader>
    <fileDesc>
      <titleStmt><title>Item {n}: {message_id}</title></titleStmt>
      <publicationStmt>
        <p>{publication}</p>
      </publicationStmt>
      <sourceDesc>
        <p>{source}</p>
      </sourceDesc>
    </fileDesc>
    <encodingDesc>
      <tagsDecl>
        <rendition xml:id="model" scheme="css">display:block; max-width:70%; margin:0.5em auto 0.5em 0; padding:0.6em 0.9em; border-radius:14px 14px 14px 2px; background:#f1f1f1;</rendition>
      </tagsDecl>
    </encodingDesc>
  </teiHeader>
  <text>
    <body>
        <div n="{n}" xml:id="item{n}">

          <p rendition="#model" xml:id="{message_id}">{sentence}</p>

        </div>
    </body>
  </text>
</TEI>
"""

XML_ID = re.compile(r"^[A-Za-z_][\w.-]*$")


def parse_bold(md: str):
    """Markdown with **bold** -> (plain text, set of bold character positions)."""
    plain, bold, on = [], set(), False
    for k, part in enumerate(md.split("**")):
        on = k % 2 == 1
        start = sum(map(len, plain))
        plain.append(part)
        if on:
            bold.update(range(start, start + len(part)))
    return "".join(plain), bold


def render(plain: str, bold: set, tei: bool = True) -> str:
    """Plain text with the bold positions wrapped in <hi rend="bold"> (XML-escaped),
    or in markdown ** when tei=False."""
    out, i = [], 0
    while i < len(plain):
        j = i
        while j < len(plain) and (j in bold) == (i in bold):
            j += 1
        seg = escape(plain[i:j]) if tei else plain[i:j]
        if i in bold:
            seg = f'<hi rend="bold">{seg}</hi>' if tei else f"**{seg}**"
        out.append(seg)
        i = j
    return "".join(out)


def main():
    SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "annotation/disagreement_label.csv"
    OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "tei_resolution/causal/label"
    rows = list(csv.DictReader(open(SRC, encoding="utf-8")))
    groups: dict[tuple[str, str], list[int]] = {}
    bolds: dict[tuple[str, str], set] = {}
    skipped = []
    for i, r in enumerate(rows, start=2):  # CSV line numbers (header is line 1)
        if not XML_ID.match(r["message_id"]):
            skipped.append((i, r["message_id"]))
            continue
        sentence, bold = parse_bold(r["sentence"])
        groups.setdefault((r["message_id"], sentence), []).append(i)
        bolds.setdefault((r["message_id"], sentence), set()).update(bold)

    OUT.mkdir(parents=True, exist_ok=True)
    index = []
    for n, ((mid, sentence), lines) in enumerate(groups.items(), start=1):
        name = f"item{n}_{mid}.tei"
        src = f"CSV line{'s' if len(lines) > 1 else ''} {', '.join(map(str, lines))} of {SRC.name}"
        (OUT / name).write_text(TEMPLATE.format(n=n, message_id=mid, publication="Annotation resolution sample, 2026",
                                                sentence=render(sentence, bolds[(mid, sentence)]),
                                                source=escape(src)), encoding="utf-8")
        index.append({"file": name, "item": n, "message_id": mid,
                      "sentence": render(sentence, bolds[(mid, sentence)], tei=False),
                      "csv_lines": " ".join(map(str, lines))})

    with open(OUT / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(index[0]))
        w.writeheader()
        w.writerows(index)

    print(f"{len(rows)} rows -> {len(index)} TEI files in {OUT}")
    if skipped:
        print(f"skipped {len(skipped)} rows without a reply message_id: {sorted({m for _, m in skipped})} "
              f"(lines {', '.join(str(i) for i, _ in skipped)})")


if __name__ == "__main__":
    main()
