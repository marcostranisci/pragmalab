"""Sample diverse single-annotator spans of the over-labelling annotators and
write them as TEI files for resolution.

For each pair with very different numbers of annotations, the annotator who
labels more (10 in 3 vs 10, 1 in 1 vs 4, 15 in 2 vs 15) gets a sample of N spans
that the other annotator did not mark (no overlap), taken from
annotation/disagreement_single_annotator_full.csv. "Diverse" means:

- labels: each label gets a share of the sample proportional to how often the
  annotator used it, with at least MIN_PER_LABEL (or all, if fewer) per label;
- wording: at most one span per group of (near-)identical span texts (same
  normalisation and >= 0.9 gestalt similarity as the squeezed disagreement file),
  as long as there are enough groups;
- messages: spans from messages not yet used are preferred.

Output: tei_resolution/causal/single_annotator/<annotator_id>/item<n>_<message_id>.tei
(one span per file, in bold, in its sentence) plus index.csv with label and span.

Usage: python annotation/sample_single_annotator_tei.py
"""
import csv
import difflib
import random
import re
from collections import Counter
from pathlib import Path
from xml.sax.saxutils import escape

from make_resolution_tei import TEMPLATE, XML_ID, parse_bold, render

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "annotation/disagreement_single_annotator_full.csv"
OUT = ROOT / "tei_resolution/causal/single_annotator"
OVERLABELLERS = {10: 3, 1: 4, 15: 2}  # annotator -> the other annotator of the pair
N = 100
MIN_PER_LABEL = 5
SEED = 42
SIM = 0.9


def norm_span(t):
    return " ".join(re.sub(r"[^\w\s]", "", t.lower()).split())


def text_groups(rows):
    """Assign each row a group id: same normalised span text or >= SIM similar."""
    reps = []
    for r in sorted(rows, key=lambda r: r["span_norm"]):
        g = next((k for k, rep in enumerate(reps)
                  if difflib.SequenceMatcher(None, rep, r["span_norm"]).ratio() >= SIM), None)
        if g is None:
            g = len(reps)
            reps.append(r["span_norm"])
        r["group"] = g


def quotas(label_counts: Counter, n: int) -> dict:
    total = sum(label_counts.values())
    q = {lab: min(c, max(MIN_PER_LABEL, round(n * c / total))) for lab, c in label_counts.items()}
    while sum(q.values()) > n:  # trim the largest quotas
        lab = max(q, key=lambda l: (q[l] - MIN_PER_LABEL, q[l]))
        q[lab] -= 1
    while sum(q.values()) < n:  # fill from labels with spare spans, most frequent first
        spare = [l for l in q if q[l] < label_counts[l]]
        if not spare:
            break
        q[max(spare, key=lambda l: label_counts[l] - q[l])] += 1
    return q


def sample(rows, n, rng):
    text_groups(rows)
    q = quotas(Counter(r["label"] for r in rows), n)
    chosen, used_groups, used_msgs = [], set(), set()
    for lab in sorted(q, key=lambda l: sum(r["label"] == l for r in rows)):  # rare labels first
        pool = [r for r in rows if r["label"] == lab]
        rng.shuffle(pool)
        picked = []
        for strict in (lambda r: r["group"] not in used_groups and r["message_id"] not in used_msgs,
                       lambda r: r["group"] not in used_groups,
                       lambda r: True):
            for r in pool:
                if len(picked) == q[lab]:
                    break
                if r not in picked and strict(r):
                    picked.append(r)
                    used_groups.add(r["group"])
                    used_msgs.add(r["message_id"])
        chosen += picked
    return chosen, q


def main():
    rows = list(csv.DictReader(open(SRC, encoding="utf-8")))
    for line, r in enumerate(rows, start=2):
        r["csv_line"] = line
        if r["annotator_1"]:
            r["by"], r["other"], ann = int(r["annotator_1_id"]), int(r["annotator_2_id"]), r["annotator_1"]
        else:
            r["by"], r["other"], ann = int(r["annotator_2_id"]), int(r["annotator_1_id"]), r["annotator_2"]
        r["label"], span = ann.split(": ", 1)
        r["span"] = span.strip('"')
        r["span_norm"] = norm_span(r["span"])

    for ann_id, other in OVERLABELLERS.items():
        pool = [r for r in rows if r["by"] == ann_id and r["other"] == other
                and XML_ID.match(r["message_id"])]
        chosen, q = sample(pool, N, random.Random(SEED))
        out = OUT / str(ann_id)
        out.mkdir(parents=True, exist_ok=True)
        for f in out.glob("*.tei"):
            f.unlink()
        index = []
        for n, r in enumerate(chosen, start=1):
            sentence, bold = parse_bold(r["sentence"])
            name = f"item{n}_{r['message_id']}.tei"
            src = (f"single-annotator span of annotator {ann_id} (not marked by {other}), "
                   f"line {r['csv_line']} of {SRC.name}")
            (out / name).write_text(TEMPLATE.format(
                n=n, message_id=r["message_id"], sentence=render(sentence, bold),
                publication="Annotation resolution sample, 2026", source=escape(src)),
                encoding="utf-8")
            index.append({"file": name, "item": n, "message_id": r["message_id"],
                          "sentence": r["sentence"], "label": r["label"], "span": r["span"],
                          "annotator_id": ann_id, "other_annotator_id": other,
                          "text_id": r["text_id"], "csv_line": r["csv_line"]})
        with open(out / "index.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(index[0]))
            w.writeheader()
            w.writerows(index)
        print(f"annotator {ann_id} (vs {other}): {len(pool)} single spans -> {len(chosen)} sampled | "
              f"{len({r['message_id'] for r in chosen})} messages, "
              f"{len({r['group'] for r in chosen})} distinct span texts | quotas {q}")


if __name__ == "__main__":
    main()
