"""Predict spans on unseen sentences with the optimised instruction of some combinations, and write the overlap of
two of them (the silver labels).

    # predictions of each combination (its 'all' run's best instruction), resumable:
    python spans/predict.py predict --out $SPANS_OUT --sentences $SPANS_OUT/unseen/sentences.csv \\
        --combos in_agreement/qwen2_5_7b/llama3_8b resolved/ministral/qwen2_5_7b
    # overlap of two combinations (CPU):
    python spans/predict.py overlap --out $SPANS_OUT --combos in_agreement/qwen2_5_7b/llama3_8b \\
        resolved/ministral/qwen2_5_7b

A combination is <version>/<task>/<reflector>; <version>/<task>/seed is the task model with the seed instruction.
predict writes <out>/unseen/<version>__<task>__<reflector>.jsonl (one line per sentence: id, answer, spans,
errors), or in --dest (e.g. the 'all' prompts on the evaluation sentences, for spans/external.py --deployed); overlap writes <out>/unseen/overlap__<a>__<b>.csv, one row per span both predict with the same label:
id, sentence, start, end, span (the words both cover), label, span_a, span_b, and the sentence's columns.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import overlap  # noqa: E402
from common import load_config, predict, seed_instruction, servers, wait_for  # noqa: E402


def instruction(out: Path, cfg: dict, combo: str) -> str:
    v, task, refl = combo.split("/")
    if refl == "seed":
        return seed_instruction(cfg)
    p = out / v / f"{task}__{refl}" / "all" / "best_instruction.txt"
    if not p.exists():
        raise SystemExit(f"!! {p} missing: the 'all' run of {combo} has not finished")
    return p.read_text()


def fname(combo: str) -> str:
    return combo.replace("/", "__")


def widen(s: str, a: int, b: int) -> tuple[int, int]:
    """Extend [a, b) to whole words."""
    while a > 0 and s[a - 1].isalnum():
        a -= 1
    while b < len(s) and s[b].isalnum():
        b += 1
    return a, b


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["predict", "overlap"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--sentences", help="CSV with id and sentence (spans/prepare_unseen.py)")
    ap.add_argument("--combos", nargs="+", required=True)
    ap.add_argument("--config")
    ap.add_argument("--chunk", type=int, default=2000, help="sentences per saved chunk")
    ap.add_argument("--dest", help="predict: folder for the .jsonl files (default <out>/unseen), e.g. "
                    "<out>/external/eval/lumi for the evaluation sentences")
    a = ap.parse_intermixed_args()
    cfg = load_config(a.config)
    out = Path(a.out)
    udir = out / "unseen"
    udir.mkdir(parents=True, exist_ok=True)
    sent_csv = Path(a.sentences or udir / "sentences.csv")
    sents = pd.read_csv(sent_csv, dtype=str, keep_default_na=False)
    items = sents[["id", "sentence"]].to_dict("records")

    if a.command == "predict":
        if a.dest:
            udir = Path(a.dest)
            udir.mkdir(parents=True, exist_ok=True)
        srv = servers(cfg)
        for combo in a.combos:
            v, task, _ = combo.split("/")
            instr = instruction(out, cfg, combo)
            path = udir / f"{fname(combo)}.jsonl"
            done = set()
            if path.exists():
                done = {json.loads(line)["id"] for line in open(path)}
            todo = [it for it in items if it["id"] not in done]
            print(f"{combo}: {len(done)} sentences done, {len(todo)} to do", flush=True)
            if not todo:
                continue
            wait_for([srv[task]])
            with open(path, "a") as f:
                for i in range(0, len(todo), a.chunk):
                    for p in predict(srv[task], instr, todo[i:i + a.chunk], cfg):
                        f.write(json.dumps(p) + "\n")
                    f.flush()
                    print(f"  {combo}: {min(i + a.chunk, len(todo))}/{len(todo)}", flush=True)
        return

    if len(a.combos) != 2:
        raise SystemExit("overlap takes exactly two combinations")
    p = [{json.loads(line)["id"]: json.loads(line)["spans"] for line in open(udir / f"{fname(c)}.jsonl")}
         for c in a.combos]
    rows = []
    for r in sents.to_dict("records"):
        s = r["sentence"]
        for o in overlap(p[0].get(r["id"], []), p[1].get(r["id"], [])):
            st, en = widen(s, o["start"], o["end"])
            ta = next(x["text"] for x in p[0][r["id"]] if x["label"] == o["label"] and x["start"] <= o["start"] < x["end"])
            tb = next(x["text"] for x in p[1][r["id"]] if x["label"] == o["label"] and x["start"] <= o["start"] < x["end"])
            rows.append({**r, "start": st, "end": en, "span": s[st:en], "label": o["label"], "span_a": ta, "span_b": tb})
    df = pd.DataFrame(rows).drop_duplicates(["id", "start", "end", "label"])
    path = udir / f"overlap__{fname(a.combos[0])}__{fname(a.combos[1])}.csv"
    df.to_csv(path, index=False)
    n_a, n_b = sum(map(len, p[0].values())), sum(map(len, p[1].values()))
    print(f"{a.combos[0]}: {n_a} spans; {a.combos[1]}: {n_b} spans; both: {len(df)} -> {path}")
    if len(df):
        print(df.label.value_counts().to_string())


if __name__ == "__main__":
    main()
