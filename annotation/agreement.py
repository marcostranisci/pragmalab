"""Inter-annotator agreement (span F1) and disagreement exports.

One annotator is treated as gold, the other as prediction; a span counts as
matched if it overlaps (by at least one character) a span of the other annotator
(with the same label, for the labelled scores). Swapping gold/prediction swaps
precision and recall, so F1 is symmetric.

Usage: python annotation/agreement.py [annotation/tasks_json.json]
"""
import csv
import difflib
import json
import re
import statistics
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

NS = "{http://www.tei-c.org/ns/1.0}"
XID = "{http://www.w3.org/XML/1998/namespace}id"
HERE = Path(__file__).parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "tasks_json.json"


def norm_label(s):
    s = re.sub(r"\s*-\s*", " - ", s.strip().lower())
    return s


def coarse(label):
    return label.split(" - ")[0]


# ---------------------------------------------------------------- text render
def render(tei):
    """Plain text of the TEI body (<lb/> -> newline) plus paragraph spans."""
    root = ET.fromstring(tei)
    out, paras = [], []
    pos = 0

    def emit(s):
        nonlocal pos
        if s:
            out.append(s)
            pos += len(s)

    def walk(el):
        if el.tag == NS + "lb":
            emit("\n")
        else:
            emit(el.text)
        for ch in el:
            walk(ch)
            emit(ch.tail)

    for div in root.iter(NS + "div"):
        for p in div.iter(NS + "p"):
            start = pos
            walk(p)
            pid = p.get(XID) or f"{div.get(XID)}/{p.get('n') or p.get('rendition', '').lstrip('#')}"
            paras.append((start, pos, pid, p.get("n")))
            emit("\n\n")
    return "".join(out), paras


def locate(text, spans):
    """Map each (start_at, end_at, highlight) to a position in `text`.

    The tool's offsets are in a slightly different rendering, shifted by a
    roughly constant amount per document; estimate the shift from unambiguous
    highlights, then pick the occurrence nearest to the expected position.
    """
    shifts = []
    for s, e, h in spans:
        occ = [m.start() for m in re.finditer(re.escape(h), text)]
        if len(occ) == 1 and len(h.strip()) > 3:
            shifts.append(s - occ[0])
    shift = statistics.median(shifts) if shifts else 0
    res = []
    for s, e, h in spans:
        occ = [(m.start(), m.end()) for m in re.finditer(re.escape(h), text)]
        if not occ:  # highlight crosses a line/paragraph break: ignore whitespace
            pat = r"\s*".join(re.escape(c) for c in h if not c.isspace())
            occ = [(m.start(), m.end()) for m in re.finditer(pat, text)] if pat else []
        if not occ:
            res.append(None)
            continue
        res.append(min(occ, key=lambda o: abs(o[0] - (s - shift))))
    return res


SENT_BOUND = re.compile(r"(?<=[.!?])\s+|\n+")


def sentence_with_bold(text, paras, spans):
    """Sentence(s) covering the union of `spans` (text coords), spans in **bold**."""
    lo, hi = min(s for s, _ in spans), max(e for _, e in spans)
    para = next((p for p in paras if p[0] <= lo < p[1]), None)
    last = next((p for p in paras if p[0] < hi <= p[1]), None)  # span may cross paragraphs
    pstart = para[0] if para else 0
    pend = max(last[1] if last else len(text), hi)
    ptext = text[pstart:pend]
    bounds = [0] + [m.end() for m in SENT_BOUND.finditer(ptext)] + [len(ptext)]
    a = max(b for b in bounds if b <= lo - pstart)
    z = min(b for b in bounds if b >= hi - pstart)
    a, z = a + pstart, z + pstart
    # merge overlapping spans, then bold (strip edge whitespace out of the **)
    merged = []
    for s, e in sorted(spans):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    pieces, cur = [], a
    for s, e in merged:
        seg = text[s:e]
        l = len(seg) - len(seg.lstrip())
        r = len(seg.rstrip())
        pieces.append(text[cur:s + l])
        pieces.append(f"**{seg.strip()}**" if seg.strip() else seg)
        cur = s + r
    pieces.append(text[cur:z])
    return re.sub(r"\s*\n\s*", " ", "".join(pieces)).strip(), (para[2] if para else "")


# ---------------------------------------------------------------- load
data = json.loads(SRC.read_text())
docs = {}  # text_id -> tei
ann = defaultdict(lambda: defaultdict(list))  # text_id -> annotator -> spans
for t in data["tasks"]:
    task = t["task"]
    for line in task["lines"]:
        tid = line["text_id"]
        docs[tid] = line["data"]["text"]
        seen = set()
        for a in line.get("annotations", []):
            v = a["value"]
            if v["purpose"] != "tagging":
                continue
            iv = v["interval"]
            lab = norm_label(v["text"])
            key = (iv["start_at"], iv["end_at"], lab)
            if key in seen:
                continue
            seen.add(key)
            ann[tid][task["annotator_id"]].append(
                dict(start=iv["start_at"], end=iv["end_at"], label=lab,
                     coarse=coarse(lab), text=iv["exact_highlight"]))

labels = sorted({s["label"] for d in ann.values() for v in d.values() for s in v})
print("labels:", labels)


# ---------------------------------------------------------------- agreement
def overlaps(a, b):
    return a["start"] < b["end"] and b["start"] < a["end"]


def match_counts(gold, pred, key):
    """(#pred matched, #pred, #gold matched, #gold) under overlap + key equality."""
    def same(a, b):
        return overlaps(a, b) and (key is None or a[key] == b[key])
    tp_p = sum(any(same(p, g) for g in gold) for p in pred)
    tp_g = sum(any(same(g, p) for p in pred) for g in gold)
    return tp_p, len(pred), tp_g, len(gold)


def prf(c):
    tp_p, n_p, tp_g, n_g = c
    p = tp_p / n_p if n_p else 0.0
    r = tp_g / n_g if n_g else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


levels = {"span (any label)": None, "coarse (boost/hedge)": "coarse", "fine (boost/hedge x content/speaker/hearer)": "label"}
pair_counts = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))
pairs_of_text = {}
for tid, by_ann in ann.items():
    anns = sorted(by_ann)
    if len(anns) != 2:
        print(f"skipping text {tid}: {len(anns)} annotators")
        continue
    g, p = anns
    pairs_of_text[tid] = (g, p)
    for name, key in levels.items():
        c = match_counts(by_ann[g], by_ann[p], key)
        for k in ((g, p), "ALL"):
            for i in range(4):
                pair_counts[k][name][i] += c[i]

# per-label F1 (one-vs-rest on fine and coarse labels)
label_counts = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))  # pair|ALL -> label -> counts
for tid, (g, p) in pairs_of_text.items():
    for lab in labels + ["boost", "hedge"]:
        k = "label" if " - " in lab else "coarse"
        G = [s for s in ann[tid][g] if s[k] == lab]
        P = [s for s in ann[tid][p] if s[k] == lab]
        c = match_counts(G, P, None)
        for key_ in ((g, p), "ALL"):
            for i in range(4):
                label_counts[key_][lab][i] += c[i]

rows = []
for k in sorted(pair_counts, key=lambda x: (x == "ALL", str(x))):
    for name in levels:
        p, r, f = prf(pair_counts[k][name])
        c = pair_counts[k][name]
        rows.append(dict(pair=("ALL (micro)" if k == "ALL" else f"{k[0]} (gold) vs {k[1]} (pred)"),
                         level=name, n_gold=c[3], n_pred=c[1],
                         precision=round(p, 4), recall=round(r, 4), f1=round(f, 4)))
for k in sorted(label_counts, key=lambda x: (x == "ALL", str(x))):
  for lab in ["boost", "hedge"] + labels:
    p, r, f = prf(label_counts[k][lab])
    c = label_counts[k][lab]
    rows.append(dict(pair=("ALL (micro)" if k == "ALL" else f"{k[0]} (gold) vs {k[1]} (pred)"),
                     level=f"label={lab}", n_gold=c[3], n_pred=c[1],
                     precision=round(p, 4), recall=round(r, 4), f1=round(f, 4)))

with open(HERE / "agreement_f1.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

print(f"\n{'pair':32} {'level':48} {'gold':>5} {'pred':>5} {'P':>6} {'R':>6} {'F1':>6}")
for r_ in rows:
    print(f"{r_['pair']:32} {r_['level']:48} {r_['n_gold']:5} {r_['n_pred']:5} "
          f"{r_['precision']:6.3f} {r_['recall']:6.3f} {r_['f1']:6.3f}")

# ---------------------------------------------------------------- disagreements
label_rows, single_rows, agree_rows = [], [], []
unlocated = 0
for tid, (a1, a2) in sorted(pairs_of_text.items()):
    text, paras = render(docs[tid])
    S1, S2 = ann[tid][a1], ann[tid][a2]
    allspans = S1 + S2
    pos = locate(text, [(s["start"], s["end"], s["text"]) for s in allspans])
    for s, loc in zip(allspans, pos):
        s["loc"] = loc

    def fmt(s):
        return f'{s["label"]}: "{s["text"].strip()}"'

    def emit(rows_, spans, c1, c2, **extra):
        nonlocal_locs = [s["loc"] for s in spans if s["loc"]]
        if not nonlocal_locs:
            global unlocated
            unlocated += 1
            sent, mid = " / ".join(f"**{s['text'].strip()}**" for s in spans), ""
        else:
            sent, mid = sentence_with_bold(text, paras, nonlocal_locs)
        rows_.append(dict(sentence=sent, message_id=mid, annotator_1=c1, annotator_2=c2,
                          text_id=tid, annotator_1_id=a1, annotator_2_id=a2, **extra))

    # 1) overlapping spans: different coarse label -> disagreement, same -> agreement
    for s1 in S1:
        for s2 in S2:
            if overlaps(s1, s2):
                if s1["coarse"] != s2["coarse"]:
                    emit(label_rows, [s1, s2], fmt(s1), fmt(s2))
                else:
                    emit(agree_rows, [s1, s2], fmt(s1), fmt(s2),
                         coarse_label=s1["coarse"],
                         same_fine_label=s1["label"] == s2["label"])
    # 2) spans annotated by only one annotator (no overlap with the other's spans)
    for s1 in S1:
        if not any(overlaps(s1, s2) for s2 in S2):
            emit(single_rows, [s1], fmt(s1), "", _s=s1, _by=a1, _missed=a2)
    for s2 in S2:
        if not any(overlaps(s2, s1) for s1 in S1):
            emit(single_rows, [s2], "", fmt(s2), _s=s2, _by=a2, _missed=a1)



# ---------------------------------------------------------------- squeeze single-annotator spans
def norm_span(t):
    return " ".join(re.sub(r"[^\w\s]", "", t.lower()).split())


def squeeze(rows_, threshold=0.9):
    """Group single-annotator spans with (near-)identical text, whatever their label.

    Text is normalised (case, punctuation, whitespace); groups whose normalised
    texts have a character similarity >= threshold (difflib ratio) are merged,
    e.g. "potential"/"potentially", "could be seen"/"could be seen as".
    """
    exact = defaultdict(list)
    for r_ in rows_:
        exact[norm_span(r_["_s"]["text"])].append(r_)
    clusters = defaultdict(list)  # representative -> rows
    for txt, rs in sorted(exact.items(), key=lambda kv: -len(kv[1])):
        rep = next((r for r in clusters
                    if difflib.SequenceMatcher(None, r, txt).ratio() >= threshold), txt)
        clusters[rep].extend(rs)

    def tally(ids):
        return "; ".join(f"{k} (x{v})" for k, v in Counter(ids).most_common())

    out = []
    for rep, rs in sorted(clusters.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        ex = rs[0]
        out.append(dict(
            sentence=ex["sentence"], message_id=ex["message_id"],
            span=rep, n=len(rs),
            label=" | ".join(f"{l} (x{c})" for l, c in Counter(
                r_["_s"]["label"] for r_ in rs).most_common()),
            variants=" | ".join(f'{t} (x{c})' for t, c in Counter(
                r_["_s"]["text"].strip() for r_ in rs).most_common()),
            annotated_by=tally(r_["_by"] for r_ in rs),
            not_annotated_by=tally(r_["_missed"] for r_ in rs),
            message_ids=" ".join(sorted({r_["message_id"] for r_ in rs})),
        ))
    return out


squeezed = squeeze(single_rows)
with open(HERE / "disagreement_single_annotator.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(squeezed[0]))
    w.writeheader()
    w.writerows(squeezed)
print(f"\nwrote disagreement_single_annotator.csv: {len(squeezed)} rows "
      f"(squeezed from {len(single_rows)} spans)")

BASE = ["sentence", "message_id", "annotator_1", "annotator_2", "text_id", "annotator_1_id", "annotator_2_id"]
for name, rs, extra in [("disagreement_label.csv", label_rows, []),
                        ("disagreement_single_annotator_full.csv", single_rows, []),
                        ("agreement.csv", agree_rows, ["coarse_label", "same_fine_label"])]:
    with open(HERE / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=BASE + extra, extrasaction="ignore")
        w.writeheader()
        w.writerows(rs)
    print(f"\nwrote {name}: {len(rs)} rows")
print("spans not located in text:", unlocated)
