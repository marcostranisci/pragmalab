"""Which combinations work best on held-out posts, and which pairs of combinations to trust together.

Reads the test predictions of the cross-validation runs (<out>/<version>/<task>__<reflector>/fold<k>/), pools the
folds (every annotated sentence is test exactly once), and writes to <out>/analysis/:

combos.csv   one row per combination (version it was optimised on, task model, reflection model) and prompt (seed or
             best): precision, recall and F1 against the aggregated and the disaggregated gold, with fine labels,
             hedge/boost only and spans only; macro-F1 over the six labels; the same on the sentences where the
             annotators disagree; F1 by reply model and by source.
pairs.csv    one row per pair of combinations (best prompts):
               agreement_f1      how much the two agree with each other (one as gold for the other, F1)
               overlap_spans     spans both predict (overlapping, same fine label): the silver labels
               overlap_precision share of those that the annotators agreed on (aggregated gold, disagreed spans
                                 left out)
               overlap_precision_any  share that at least one annotator marked with that label
               overlap_recall    share of the aggregated gold spans that the overlap finds
               same_task         both combinations use the same task model (their errors are less independent)
             sorted by agreement_f1 (your selection criterion); look at overlap_precision and overlap_recall to see
             whether the most agreeing pair is also right.

    python spans/analyze.py --out $SPANS_OUT
"""
import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import VERSIONS, _ov, coarse, counts, gold, load_config, load_sentences, prf  # noqa: E402


def add(c, d):
    return [a + b for a, b in zip(c, d)]


def scores(preds: dict, items: list[dict], prefix: str) -> dict:
    res = {}
    for v in VERSIONS:
        for key in ("label", "coarse", "span"):
            c = [0, 0, 0, 0]
            for it in items:
                for g in gold(it, v):
                    c = add(c, counts(preds.get(it["id"], []), g, key))
            p, r, f = prf(c)
            res.update({f"{prefix}{v}_{key}_p": p, f"{prefix}{v}_{key}_r": r, f"{prefix}{v}_{key}_f1": f})
        per_label = []
        for lab in LABELS:
            c = [0, 0, 0, 0]
            for it in items:
                for g in gold(it, v):
                    gl = dict(g, spans=[s for s in g["spans"] if lab in s["labels"]])
                    c = add(c, counts([p for p in preds.get(it["id"], []) if p["label"] == lab], gl))
            per_label.append(prf(c)[2])
        res[f"{prefix}{v}_macro_f1"] = sum(per_label) / len(per_label)
    return res


def overlap(a: list[dict], b: list[dict]) -> list[dict]:
    """Spans predicted by both (overlapping, same label): the intersection, labelled."""
    out = []
    for p in a:
        for q in b:
            if p["label"] and p["label"] == q["label"] and _ov(p, q):
                out.append({"start": max(p["start"], q["start"]), "end": min(p["end"], q["end"]), "label": p["label"]})
    return out


def main():
    global LABELS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    LABELS = cfg["labels"]
    items = load_sentences(cfg["data"]["files"])
    by_id = {it["id"]: it for it in items}
    k = int(cfg["folds"])

    # predictions[(version, task, reflector, prompt)][sentence id] = spans
    preds = defaultdict(dict)
    missing = []
    for v in VERSIONS:
        for d in sorted((Path(a.out) / v).glob("*__*")):
            task, refl = d.name.split("__")
            for f in range(k):
                p = d / f"fold{f}" / "test_predictions.jsonl"
                if not (d / f"fold{f}" / "report.json").exists():
                    missing.append(f"{v}/{d.name}/fold{f}")
                    continue
                for line in open(p):
                    r = json.loads(line)
                    preds[(v, task, refl, r["prompt"])][r["id"]] = r["spans"]
    if missing:
        print(f"!! {len(missing)} cross-validation runs not finished, left out: {missing[:5]}...")
    combos = [c for c in preds if len(preds[c]) == len(items)]
    partial = [c for c in preds if c not in combos]
    if partial:
        print(f"!! {len(partial)} combinations without every fold, left out: {partial[:5]}")
    if not combos:
        raise SystemExit("no combination with all folds finished")

    disagree = [it for it in items if any(p1 and p2 and p1[2] != p2[2] for p1, p2 in it["pairs"])
                or any(bool(p1) != bool(p2) for p1, p2 in it["pairs"])]
    rows = []
    for c in combos:
        v, task, refl, prompt = c
        r = {"version": v, "task": task, "reflector": refl, "prompt": prompt,
             **scores(preds[c], items, ""), **scores(preds[c], disagree, "disagree_")}
        for field in ("reply_model", "source"):
            for val in sorted({it[field] for it in items}):
                sub = [it for it in items if it[field] == val]
                for vv in VERSIONS:
                    cc = [0, 0, 0, 0]
                    for it in sub:
                        for g in gold(it, vv):
                            cc = add(cc, counts(preds[c].get(it["id"], []), g))
                    r[f"{vv}_label_f1_{field}={val}"] = prf(cc)[2]
        rows.append(r)
    outdir = Path(a.out) / "analysis"
    outdir.mkdir(exist_ok=True)
    cdf = pd.DataFrame(rows).sort_values("aggregated_label_f1", ascending=False)
    cdf.to_csv(outdir / "combos.csv", index=False)
    print(f"{outdir / 'combos.csv'}: {len(cdf)} combinations x prompts ({len(items)} sentences, "
          f"{len(disagree)} with disagreement)")
    show = ["version", "task", "reflector", "prompt", "aggregated_label_f1", "aggregated_macro_f1",
            "disaggregated_label_f1", "disagree_disaggregated_label_f1"]
    print(cdf[show].round(3).to_string(index=False))

    best = [c for c in combos if c[3] == "best"]
    prs = []
    for x, y in itertools.combinations(best, 2):
        agree = [0, 0, 0, 0]
        ov = {"n": 0, "tp": 0, "tp_any": 0}
        gold_found = [0, 0]
        for it in items:
            px, py = preds[x].get(it["id"], []), preds[y].get(it["id"], [])
            agree = add(agree, counts(px, {"spans": [dict(s, labels=[s["label"]]) for s in py if s["label"]],
                                           "ignore": []}))
            o = overlap(px, py)
            g = gold(it, "aggregated")[0]
            c = counts(o, g)
            ov["n"] += c[1]
            ov["tp"] += c[0]
            gold_found = add(gold_found, [c[2], c[3]])
            either = {"spans": [s for gg in gold(it, "disaggregated") for s in gg["spans"]], "ignore": []}
            ov["tp_any"] += counts(o, either)[0]
        prs.append({"a": "/".join(x[:3]), "b": "/".join(y[:3]), "agreement_f1": prf(agree)[2],
                    "overlap_spans": ov["n"], "overlap_precision": ov["tp"] / ov["n"] if ov["n"] else 0,
                    "overlap_precision_any": ov["tp_any"] / ov["n"] if ov["n"] else 0,
                    "overlap_recall": gold_found[0] / gold_found[1] if gold_found[1] else 0,
                    "same_task": x[1] == y[1], "same_version": x[0] == y[0]})
    pdf = pd.DataFrame(prs).sort_values("agreement_f1", ascending=False)
    pdf.to_csv(outdir / "pairs.csv", index=False)
    print(f"\n{outdir / 'pairs.csv'}: {len(pdf)} pairs; the 10 that agree most:")
    print(pdf.head(10).round(3).to_string(index=False))
    print("\nthe 10 with the most precise overlap (at least 30% recall):")
    print(pdf[pdf.overlap_recall >= 0.3].sort_values("overlap_precision", ascending=False).head(10)
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
