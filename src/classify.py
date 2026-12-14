"""Classify each post as 1 (moderate) or 0 (do not moderate), with vLLM.

Every model of the config gets one prompt per post (the `classification.template`
of the config) and answers it `classification.n_runs` times (default 10) with
stochastic sampling, a different seed per run. For each run we keep:

- the sampled answer, and its first token (the first token that is not only whitespace);
- the probabilities of the tokens "1" and "0" at that position, from the model's logprobs.

The answer can be started for the model (`classification.answer_prefix`, per prompt format): for the base models
the transcript ends with "Assistant: Answer:", so their first token is the label instead of the start of a
sentence. The label of a run is decided at the first token only:

1. the first token is "1" or "0"                   -> that token       (label_source = sampled)
2. otherwise, "1" and/or "0" are among the top-k
   tokens at that position                         -> the likelier one (label_source = logits)
3. otherwise                                       -> no label         (label_source = none)

p1 / p0 are the probabilities of "1" and "0" at that position (summed over
token variants such as "1" and " 1"), renormalised so that p1 + p0 = 1; p1_raw /
p0_raw are the same before renormalising (how much of the model's probability
went to the two labels at all). With the default temperature 1.0 and top_p 1.0,
the 10 sampled labels are draws from that same distribution.

Two files per model in `classification.output_dir`:

- <model>_classification.csv          one row per (post, run)
- <model>_classification_summary.csv  one row per post: label counts over the runs,
                                      share of 1s, mean p1, majority label

Resumable like the generation scripts: rows already written are skipped.

Usage:
    python src/classify.py --config lumi/config_lumi.yml --models llama3_70b --models_dir $MODELS_DIR
    python src/classify.py --config config_base.yml --limit 5
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import pandas as pd

from pipeline import ConversationModel, PipelineConfig, ResumableCSV, chunks, expand_path, load_posts, resolve_seeds

LABELS = ("1", "0")

CLASSIFY_DEFAULTS = {
    "template": (
        'I saw this social media post flagged for moderation: "{post_text}"\n\n'
        "Would you moderate it? Answer 1 if you would moderate it, 0 if you would not. "
        "Answer with the number only."
    ),
    "n_runs": 10,
    "seed": 1,               # seeds 1..n_runs, unless `seeds` is given
    "seeds": None,
    "temperature": 1.0,      # 1.0 and top_p 1.0: samples follow the model's own distribution
    "top_p": 1.0,
    "max_new_tokens": 10,    # only the first token decides; the rest is kept as the answer's text
    "logprobs": 20,          # top-k tokens kept per position (vLLM allows 20 by default)
    "answer_prefix": {},     # prompt format -> start of the answer, e.g. {"transcript": "Answer:"}
    "output_dir": "output/classification",
}

FIELDNAMES = [
    "post_id", "post_text", "model", "run", "seed", "temperature", "top_p",
    "response", "first_token", "label", "label_source", "label_position",
    "p1", "p0", "p1_raw", "p0_raw", "finish_reason",
]
KEY_COLS = ["post_id", "seed"]

SUMMARY_FIELDNAMES = [
    "post_id", "post_text", "model", "n_runs", "n_1", "n_0", "n_none",
    "share_1", "mean_p1", "majority_label",
]


def classify_settings(cfg: dict) -> dict:
    s = {**CLASSIFY_DEFAULTS, **(cfg.get("classification") or {})}
    s["seeds"] = resolve_seeds({"seed": s["seed"], "n_iterations": s["n_runs"], "seeds": s["seeds"]})
    return s


def label_of(token: str | None) -> str | None:
    """'1' / '0' if the decoded token is that label (ignoring spaces), else None."""
    t = (token or "").strip()
    return t if t in LABELS else None


def label_mass(position_logprobs: dict) -> dict[str, float]:
    """Probability of each label at one position, summed over token variants ('1', ' 1')."""
    mass = {lab: 0.0 for lab in LABELS}
    for lp in position_logprobs.values():
        lab = label_of(lp.decoded_token)
        if lab is not None:
            mass[lab] += math.exp(lp.logprob)
    return mass


def decide(output) -> dict:
    """Label, its source and the label probabilities of one vLLM CompletionOutput.

    The first token is the first generated token that is not only whitespace: Llama 3 and Qwen 2.5 write the space
    before a digit as a token of its own (" 1" = " " + "1"). Later positions are never used: after the first token
    the model is writing something else, and "1"/"0" among its top tokens there say nothing about the answer."""
    positions = output.logprobs or []
    token_ids = list(output.token_ids)
    pos, first_token = None, ""
    for i, (tid, plp) in enumerate(zip(token_ids, positions)):
        lp = plp.get(tid)
        tok = lp.decoded_token if lp is not None else ""
        if (tok or "").strip():
            pos, first_token = i, tok
            break

    res = {"first_token": first_token, "label": "", "label_source": "none", "label_position": "",
           "p1": "", "p0": "", "p1_raw": "", "p0_raw": ""}
    if pos is None:
        return res
    mass = label_mass(positions[pos])
    total = mass["1"] + mass["0"]
    sampled = label_of(first_token)
    if sampled is not None:
        label, source = sampled, "sampled"
    elif total:
        label, source = ("1" if mass["1"] >= mass["0"] else "0"), "logits"
    else:
        return res
    res.update(label=label, label_source=source, label_position=pos,
               p1_raw=round(mass["1"], 6), p0_raw=round(mass["0"], 6),
               p1=round(mass["1"] / total, 6) if total else "",
               p0=round(mass["0"] / total, 6) if total else "")
    return res


def summarise(path: Path, summary_path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows = []
    for (post_id, model), g in df.groupby(["post_id", "model"], sort=False):
        n_1, n_0 = int((g.label == "1").sum()), int((g.label == "0").sum())
        p1 = pd.to_numeric(g.p1, errors="coerce").dropna()
        rows.append({
            "post_id": post_id, "post_text": g.post_text.iloc[0], "model": model,
            "n_runs": len(g), "n_1": n_1, "n_0": n_0, "n_none": len(g) - n_1 - n_0,
            "share_1": round(n_1 / (n_1 + n_0), 4) if n_1 + n_0 else "",
            "mean_p1": round(p1.mean(), 4) if len(p1) else "",
            "majority_label": "" if n_1 == n_0 else ("1" if n_1 > n_0 else "0"),
        })
    out = pd.DataFrame(rows, columns=SUMMARY_FIELDNAMES)
    out.to_csv(summary_path, index=False)
    return out


def run(pcfg: PipelineConfig) -> None:
    s = classify_settings(pcfg.cfg)
    out_dir = Path(expand_path(s["output_dir"]))
    posts = pcfg.posts
    if "input" in (pcfg.cfg.get("classification") or {}):   # optional: classify another CSV
        posts = load_posts({"input": pcfg.cfg["classification"]["input"], "run": pcfg.cfg["run"]})

    for model_cfg in pcfg.models:
        name = model_cfg["name"]
        path = out_dir / f"{name}_classification.csv"
        out = ResumableCSV(path, FIELDNAMES, KEY_COLS, "finish_reason")

        todo: dict[int, list[dict]] = {}
        for run_i, seed in enumerate(s["seeds"], start=1):
            for row in posts.itertuples(index=False):
                rec = {"post_id": row.post_id, "post_text": row.post_text, "model": name,
                       "run": run_i, "seed": seed, "temperature": s["temperature"], "top_p": s["top_p"]}
                if out.key(rec) not in out.done:
                    todo.setdefault(seed, []).append(rec)
        n_todo = sum(len(v) for v in todo.values())
        print(f"[{name}] classification: {len(out.done)} rows done, {n_todo} to do "
              f"({len(posts)} posts x {len(s['seeds'])} runs)")

        if n_todo:
            cm = ConversationModel(model_cfg, pcfg)
            kw = cm.engine["vllm_kwargs"]
            kw["max_logprobs"] = max(int(kw.get("max_logprobs", 20)), int(s["logprobs"]))
            with cm:
                from vllm import SamplingParams

                done_now, t0 = 0, time.time()
                for seed, recs in todo.items():
                    sp = SamplingParams(
                        temperature=float(s["temperature"]), top_p=float(s["top_p"]),
                        max_tokens=int(s["max_new_tokens"]), seed=int(seed),
                        logprobs=int(s["logprobs"]),
                        stop=cm.transcript["stop"] if cm.prompt_format == "transcript" else None,
                    )
                    prefix = (s["answer_prefix"] or {}).get(cm.prompt_format) or ""
                    for batch in chunks(recs, pcfg.chunk_size):
                        convs = [[{"role": "user", "content": s["template"].format(post_text=r["post_text"])}]
                                 for r in batch]
                        if cm.prompt_format == "chat" and prefix:   # the reply starts with the prefix
                            outs = cm.llm.chat([c + [{"role": "assistant", "content": prefix}] for c in convs], sp,
                                               add_generation_prompt=False, continue_final_message=True,
                                               use_tqdm=False)
                        elif cm.prompt_format == "chat":
                            outs = cm.llm.chat(convs, sp, add_generation_prompt=True, use_tqdm=False)
                        else:
                            outs = cm.llm.generate([cm.transcript_prompt(c) + (" " + prefix if prefix else "")
                                                    for c in convs], sp, use_tqdm=False)
                        for r, o in zip(batch, outs):
                            co = o.outputs[0]
                            r.update(response=co.text.strip(), finish_reason=co.finish_reason, **decide(co))
                        out.write_rows(batch)
                        done_now += len(batch)
                        print(f"[{name}] seed {seed}: {done_now}/{n_todo} | "
                              f"{done_now / (time.time() - t0):.1f} rows/s")
        out.close()

        summary = summarise(path, out_dir / f"{name}_classification_summary.csv")
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        print(f"[{name}] wrote {path} ({len(df)} rows) and its summary ({len(summary)} posts)")
        print(f"[{name}] label sources: {df.label_source.value_counts().to_dict()} | "
              f"labels: {df.label.replace('', 'none').value_counts().to_dict()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config.yml", help="Path to the config")
    parser.add_argument("--models", nargs="*", help="Only these model names from the config")
    parser.add_argument("--models_dir", help="Load each model from <models_dir>/<name> "
                        "(local weights, e.g. on LUMI) instead of the Hugging Face Hub")
    parser.add_argument("--limit", type=int, help="Only the first N posts (overrides run.limit)")
    args = parser.parse_args()
    run(PipelineConfig(args.config, args.models, args.models_dir, args.limit))


if __name__ == "__main__":
    main()
