"""Which combinations work best on held-out posts, and which pairs of combinations to trust together.

Reads the test predictions of the cross-validation runs (<out>/<version>/<task>__<reflector>/fold<k>/), pools the
folds (every annotated sentence is test exactly once), and writes to <out>/analysis/:

combos.csv   one row per combination (version it was optimised on, task model, reflection model) and prompt (seed or
             best), scored against every version on the sentences that version contains: precision, recall and F1
             of the spans with their label (hedge/boost) and of the spans alone; macro-F1 over hedge and boost; the
             same on the sentences where the annotators disagree; F1 by reply model and by dataset.
pairs.csv    one row per pair of combinations (best prompts):
               agreement_f1            how much the two agree with each other (one as gold for the other, F1),
                                       on every sentence
               overlap_spans           spans both predict (overlapping, same label): the silver labels
               overlap_precision_<v>   share of those that are right according to version v
               overlap_recall_<v>      share of version v's gold spans that the overlap finds
               same_task               both use the same task model (their errors are less independent)
             sorted by agreement_f1 (your selection criterion); the precision and recall columns show whether the
             most agreeing pair is also right.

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
from common import _ov, counts, gold, load_config, load_corpus, prf, versions  # noqa: E402


def add(c, d):
    return [a + b for a, b in zip(c, d)]


def tally(preds: dict, items: list[dict], v: str, key: str = "label", label: str | None = None):
    c = [0, 0, 0, 0]
    for it in items:
        if v not in it["gold"]:
            continue
        ps = preds.get(it["id"], [])
        for g in gold(it, v):
            if label:
                g = dict(g, spans=[s for s in g["spans"] if label in s["labels"]])
                ps = [p for p in preds.get(it["id"], []) if p["label"] == label]
            c = add(c, counts(ps, g, key))
    return c


def scores(preds: dict, items: list[dict], cfg: dict, prefix: str) -> dict:
    res = {}
    for v in versions(cfg):
        for key in ("label", "span"):
            p, r, f = prf(tally(preds, items, v, key))
            res.update({f"{prefix}{v}_{key}_p": p, f"{prefix}{v}_{key}_r": r, f"{prefix}{v}_{key}_f1": f})
        res[f"{prefix}{v}_macro_f1"] = sum(prf(tally(preds, items, v, label=lab))[2]
                                           for lab in cfg["labels"]) / len(cfg["labels"])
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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    vs = versions(cfg)
    items = load_corpus(cfg)
    k = int(cfg["folds"])

    # predictions[(version, task, reflector, prompt)][sentence id] = spans
    preds = defaultdict(dict)
    missing = []
    for v in vs:
        for d in sorted((Path(a.out) / v).glob("*__*")):
            task, refl = d.name.split("__")
            for f in range(k):
                if not (d / f"fold{f}" / "report.json").exists():
                    missing.append(f"{v}/{d.name}/fold{f}")
                    continue
                for line in open(d / f"fold{f}" / "test_predictions.jsonl"):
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

    disagree = [it for it in items if it["disagreement"]]
    rows = []
    for c in combos:
        v, task, refl, prompt = c
        r = {"version": v, "task": task, "reflector": refl, "prompt": prompt,
             **scores(preds[c], items, cfg, ""), **scores(preds[c], disagree, cfg, "disagree_")}
        for field in ("reply_model", "dataset"):
            for val in sorted({it[field] for it in items}):
                sub = [it for it in items if it[field] == val]
                for vv in vs:
                    r[f"{vv}_label_f1_{field}={val}"] = prf(tally(preds[c], sub, vv))[2]
        rows.append(r)
    outdir = Path(a.out) / "analysis"
    outdir.mkdir(exist_ok=True)
    cdf = pd.DataFrame(rows).sort_values(f"{vs[0]}_label_f1", ascending=False)
    cdf.to_csv(outdir / "combos.csv", index=False)
    print(f"{outdir / 'combos.csv'}: {len(cdf)} combinations x prompts ({len(items)} sentences, "
          f"{len(disagree)} with disagreement)")
    show = ["version", "task", "reflector", "prompt"] + [f"{v}_label_f1" for v in vs] + [f"{vs[0]}_macro_f1"]
    print(cdf[show].round(3).to_string(index=False))

    best = [c for c in combos if c[3] == "best"]
    prs = []
    for x, y in itertools.combinations(best, 2):
        agree = [0, 0, 0, 0]
        n_ov = 0
        ov = {v: [0, 0, 0, 0] for v in vs}
        for it in items:
            px, py = preds[x].get(it["id"], []), preds[y].get(it["id"], [])
            agree = add(agree, counts(px, {"spans": [dict(s, labels=[s["label"]]) for s in py if s["label"]],
                                           "ignore": []}))
            o = overlap(px, py)
            n_ov += len(o)
            for v in vs:
                if v in it["gold"]:
                    for g in gold(it, v):
                        ov[v] = add(ov[v], counts(o, g))
        row = {"a": "/".join(x[:3]), "b": "/".join(y[:3]), "agreement_f1": prf(agree)[2], "overlap_spans": n_ov}
        for v in vs:
            p, r, _ = prf(ov[v])
            row[f"overlap_precision_{v}"], row[f"overlap_recall_{v}"] = p, r
        row.update(same_task=x[1] == y[1], same_version=x[0] == y[0])
        prs.append(row)
    pdf = pd.DataFrame(prs).sort_values("agreement_f1", ascending=False)
    pdf.to_csv(outdir / "pairs.csv", index=False)
    print(f"\n{outdir / 'pairs.csv'}: {len(pdf)} pairs; the 10 that agree most:")
    print(pdf.head(10).round(3).to_string(index=False))
    v0 = vs[0]
    print(f"\nthe 10 with the most precise overlap on {v0} (at least 30% recall):")
    print(pdf[pdf[f"overlap_recall_{v0}"] >= 0.3].sort_values(f"overlap_precision_{v0}", ascending=False).head(10)
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
