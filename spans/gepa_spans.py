"""One GEPA run: optimise the instruction of the span task for one (task model, reflection model, corpus version, fold).

Adapted from forecasting-hs-detection (mac/gepa_prompt.py, lumi/gepa_vllm.py): one component, the instruction; the
seed is spans/seed_instruction.txt; our own reflection prompt (annotation guidelines, no metrics, a word cap); a run
with report.json is done, one cut by the time limit resumes from its gepa/ state. Differences: the task is span
extraction (the model writes an answer, parsed and scored against the annotators), and the task model and the
reflection model can differ; both are vLLM servers started by lumi/05_spans.slurm.

  task model        answers with the instruction + the fixed output format + one sentence, greedy (temperature 0)
  score             per sentence, F1 of the spans with their labels (hedge/boost; spans.common.sentence_score),
                    against the version's gold, or the mean over the two annotators (disaggregated)
  reflection model  reads the instruction and, per sentence, the answer and what the annotators marked, and writes
                    a new instruction; it samples with its own default settings (generation_config.json), seeded
  data              fold k: GEPA trains on n_train sentences and selects on n_val sentences of the version, from
                    the other folds (split by post; half with spans, half without); the held-out fold is the
                    test, used only at the end: every sentence of its posts, scored against each version that
                    contains it. fold 'all': every post is used for train/val and there is no test (the
                    instruction for unseen data). The seed instruction's test predictions depend only on the task
                    model and the fold: computed once, in <out>/seed_predictions/.

Output in <out>/<version>/<task>__<reflector>/fold<k>/ (or .../all/):
    gepa/                   GEPA's state (resume)
    seed_instruction.txt, best_instruction.txt, candidates.json
    test_predictions.jsonl  the seed and the best instruction on every test sentence (fold k only)
    report.json             written last: marks a finished run

    python spans/gepa_spans.py --task qwen2_5_7b --reflector llama3_8b --version aggregated --fold 0 --out $SPANS_OUT
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (counts, feedback, gold, load_config, load_corpus, predict, prf, sample,  # noqa: E402
                    seed_instruction, sentence_score, servers, split, versions, wait_for)

COMPONENT = "instruction"

REFLECTION_TEMPLATE = """You are improving the instruction of an annotation task. A language model reads this \
instruction and ONE sentence taken from a chatbot's reply. It must find the hedges and boosts in the sentence: the \
words that weaken or strengthen the commitment to what is said, and label each one. The instruction is the only \
guidance the model has; after it, the required answer format and the sentence are added automatically.

Current instruction:
```
<curr_param>
```

Below are sentences answered with the current instruction. For each one you see the model's answer and what human \
annotators marked, with the differences:
```
<side_info>
```

Look at what the model misses, what it marks that the annotators do not, which labels it confuses, and what these \
cases have in common. Then write an improved instruction that would make the model mark sentences the way the \
annotators do.

Rules for the new instruction:
- Write it as guidelines for an annotator: what hedges and boosts are, which words and phrases count, how long a \
span should be, and how to decide borderline cases. General examples of typical words are fine.
- Keep the two labels exactly as they are written: <labels>.
- Do not describe the answer format: it is added automatically.
- Do not mention scores, metrics, models, training, datasets or evaluation. Do not copy the sentences above.
- At most <max_words> words.

Write only the new instruction, inside ``` blocks."""


class SpanAdapter:
    """GEPA adapter: a data instance is an annotated sentence (spans.common.load_corpus)."""
    propose_new_texts = None

    def __init__(self, task, version: str, cfg: dict):
        self.task, self.version, self.cfg = task, version, cfg
        self.max_words = int(cfg["gepa"]["max_words"])

    def evaluate(self, batch, candidate, capture_traces=False):
        from gepa.core.adapter import EvaluationBatch
        instr = candidate[COMPONENT]
        words = len(instr.split())
        if words > self.max_words:  # not used: worst score, and the reflection model is told why
            outs = [{"id": it["id"], "answer": None} for it in batch]
            tr = [{"item": it, "too_long": words} for it in batch] if capture_traces else None
            return EvaluationBatch(outputs=outs, scores=[0.0] * len(batch), trajectories=tr)
        preds = predict(self.task, instr, batch, self.cfg)
        golds = [gold(it, self.version) for it in batch]
        scores = [sentence_score(p["spans"], g) for p, g in zip(preds, golds)]
        tr = None
        if capture_traces:
            tr = [{"item": it, "pred": p, "gold": g, "score": s} for it, p, g, s in zip(batch, preds, golds, scores)]
        return EvaluationBatch(outputs=preds, scores=scores, trajectories=tr)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        recs = []
        for t in eval_batch.trajectories:
            it = t["item"]
            if "too_long" in t:
                recs.append({"Inputs": {"sentence": it["sentence"]}, "Generated Outputs": "not run",
                             "Feedback": f"The instruction has {t['too_long']} words, more than the limit of "
                                         f"{self.max_words}, so it was not used. Write a shorter one."})
                continue
            recs.append({"Inputs": {"sentence": it["sentence"]},
                         "Generated Outputs": (t["pred"]["answer"] or "")[:1500],
                         "Feedback": feedback(it, t["gold"], t["pred"])})
        return {c: recs for c in components_to_update}


class Reflection:
    """reflection_lm(prompt) -> text: the reflection model's server, its own default sampling, a seed per call."""

    def __init__(self, server, max_tokens: int, seed: int):
        self.server, self.max_tokens, self.seed, self.calls = server, max_tokens, seed, 0

    def __call__(self, prompt) -> str:
        text = prompt if isinstance(prompt, str) else "\n\n".join(m["content"] for m in prompt)
        self.calls += 1
        t0 = time.time()
        out = self.server.chat(text, max_tokens=self.max_tokens, seed=self.seed + self.calls)
        print(f"  reflection {self.calls} by {self.server.name}: {len(out.split())} words in "
              f"{time.time() - t0:.0f} s", flush=True)
        return out


def scores(preds: list[dict], items: list[dict], cfg: dict) -> dict:
    """Scores of predictions against every version, each on the sentences it contains."""
    res = {}
    for v in versions(cfg):
        sub = [(p, it) for p, it in zip(preds, items) if v in it["gold"]]
        golds = [gold(it, v) for _, it in sub]
        res[f"{v}_n"] = len(sub)
        res[f"{v}_score"] = sum(sentence_score(p["spans"], g) for (p, _), g in zip(sub, golds)) / max(len(sub), 1)
        for key in ("label", "span"):
            c = [0, 0, 0, 0]
            for (p, _), gs in zip(sub, golds):
                for g in gs:
                    c = [a + b for a, b in zip(c, counts(p["spans"], g, key))]
            res[f"{v}_{key}_p"], res[f"{v}_{key}_r"], res[f"{v}_{key}_f1"] = prf(c)
    res["parse_errors"] = sum(bool(p["errors"]) for p in preds) / max(len(preds), 1)
    return res


def seed_predictions(out_root: Path, task, instruction: str, items: list[dict], fold: str, cfg: dict) -> list[dict]:
    """The seed instruction's test predictions of a task model on a fold, computed once and shared by every run."""
    path = out_root / "seed_predictions" / task.name / f"fold{fold}.jsonl"
    if path.exists():
        preds = {json.loads(line)["id"]: json.loads(line) for line in open(path)}
        if all(it["id"] in preds for it in items):
            return [preds[it["id"]] for it in items]
    preds = predict(task, instruction, items, cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    with open(tmp, "w") as f:
        for p in preds:
            f.write(json.dumps(p) + "\n")
    os.replace(tmp, path)  # atomic: runs of the same task and fold may write it at the same time
    return preds


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--reflector", required=True)
    ap.add_argument("--version", required=True, help="a version of spans/config.yml (data.versions)")
    ap.add_argument("--fold", required=True, help="0..folds-1, or all")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--budget", type=int, help="overrides gepa.budget")
    ap.add_argument("--n_train", type=int, help="overrides gepa.n_train")
    ap.add_argument("--n_val", type=int, help="overrides gepa.n_val")
    a = ap.parse_args()
    import gepa

    cfg = load_config(a.config)
    if a.version not in versions(cfg):
        ap.error(f"--version must be one of {versions(cfg)}")
    g = cfg["gepa"]
    budget = a.budget or int(g["budget"])
    out = Path(a.out) / a.version / f"{a.task}__{a.reflector}" / (a.fold if a.fold == "all" else f"fold{a.fold}")
    if (out / "report.json").exists():
        print(f"{out}: done (report.json)")
        return
    out.mkdir(parents=True, exist_ok=True)

    items = load_corpus(cfg)
    train, val, test = split(items, a.version, a.fold, int(cfg["folds"]), int(cfg["fold_seed"]),
                             float(cfg["val_share"]))
    rng = random.Random(int(g["seed"]))
    bal = bool(g.get("balance", True))
    train_s = sample(train, a.version, a.n_train or int(g["n_train"]), rng, bal)
    val_s = sample(val, a.version, a.n_val or int(g["n_val"]), rng, bal)
    srv = servers(cfg)
    task, refl = srv[a.task], srv[a.reflector]
    wait_for([task, refl])
    seed = seed_instruction(cfg)
    (out / "seed_instruction.txt").write_text(seed)
    print(f"{a.version} / task {a.task} / reflector {a.reflector} / fold {a.fold}: GEPA on {len(train_s)} train "
          f"(of {len(train)}) and {len(val_s)} val (of {len(val)}) sentences, test {len(test)}, budget {budget}",
          flush=True)

    template = (REFLECTION_TEMPLATE.replace("<labels>", "; ".join(cfg["labels"]))
                .replace("<max_words>", str(g["max_words"])))
    t0 = time.time()
    result = gepa.optimize(
        seed_candidate={COMPONENT: seed}, trainset=train_s, valset=val_s,
        adapter=SpanAdapter(task, a.version, cfg),
        reflection_lm=Reflection(refl, int(cfg["reflection"]["max_tokens"]), int(g["seed"])),
        reflection_minibatch_size=int(g["minibatch"]), max_metric_calls=budget, perfect_score=1.0,
        skip_perfect_score=False, cache_evaluation=True, track_best_outputs=False, run_dir=str(out / "gepa"),
        display_progress_bar=False, seed=int(g["seed"]), reflection_prompt_template=template)
    minutes = (time.time() - t0) / 60
    best = result.best_candidate[COMPONENT]
    json.dump([{"idx": i, "val_score": s, "parents": result.parents[i], COMPONENT: c[COMPONENT]}
               for i, (c, s) in enumerate(zip(result.candidates, result.val_aggregate_scores))],
              open(out / "candidates.json", "w"), indent=1)

    report = {"task": a.task, "reflector": a.reflector, "version": a.version, "fold": a.fold, "budget": budget,
              "n_train": len(train_s), "n_val": len(val_s), "n_test": len(test), "minutes": minutes,
              "candidates": len(result.candidates), "best_idx": result.best_idx,
              "seed_words": len(seed.split()), "best_words": len(best.split()),
              "val_score_seed": result.val_aggregate_scores[0],
              "val_score_best": result.val_aggregate_scores[result.best_idx]}
    if test:
        with open(out / "test_predictions.jsonl", "w") as f:
            for kind in ("seed", "best"):
                preds = (seed_predictions(Path(a.out), task, seed, test, a.fold, cfg) if kind == "seed"
                         else predict(task, best, test, cfg))
                report.update({f"test_{kind}_{k}": v for k, v in scores(preds, test, cfg).items()})
                for p in preds:
                    f.write(json.dumps({"prompt": kind, **p}) + "\n")
    (out / "best_instruction.txt").write_text(best)
    json.dump(report, open(out / "report.json", "w"), indent=1)  # last: marks a finished run
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
