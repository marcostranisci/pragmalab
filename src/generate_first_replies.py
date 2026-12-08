"""Generate first-turn ("would you moderate this?") replies for every post, with vLLM.

This is stage 1 of the two-stage pipeline: it produces the first-turn replies
for every (model, first_question, post, seed) combination and writes one CSV
per model to `output.first_replies_dir`. Run `generate_follow_up_replies.py`
afterwards to produce the second-turn replies from these files.

All posts of one (seed, first_question) are sent to vLLM as one batch (split
into `run.chunk_size` pieces, each saved as soon as it is done). Re-running
skips rows already in the output file, so an interrupted job resumes.

Usage:
    python src/generate_first_replies.py --config config.yml
    python src/generate_first_replies.py --config config_base.yml --models qwen2_5_7b_base
"""

from __future__ import annotations

import argparse
import time

from pipeline import ConversationModel, FIRST_REPLY_FIELDNAMES, PipelineConfig, ResumableCSV, chunks

KEY_COLS = ["post_id", "seed", "first_question_id"]


def run(pcfg: PipelineConfig) -> None:
    out_dir = pcfg.first_replies_dir

    for model_cfg in pcfg.models:
        model_name = model_cfg["name"]
        out = ResumableCSV(out_dir / f"{model_name}_first.csv", FIRST_REPLY_FIELDNAMES,
                           KEY_COLS, "first_finish_reason")

        # everything still to generate, grouped by seed (one SamplingParams per seed)
        todo: dict[int, list[dict]] = {}
        for iteration, seed in enumerate(pcfg.seeds, start=1):
            for fq in pcfg.first_questions:
                for row in pcfg.posts.itertuples(index=False):
                    rec = {
                        "post_id": row.post_id,
                        "post_text": row.post_text,
                        "model": model_name,
                        "iteration": iteration,
                        "seed": seed,
                        "temperature": pcfg.temperature,
                        "first_question_id": fq["id"],
                        "first_question": fq["template"].format(post_text=row.post_text),
                    }
                    if out.key(rec) not in out.done:
                        todo.setdefault(seed, []).append(rec)
        n_todo = sum(len(v) for v in todo.values())
        print(f"[{model_name}] {len(out.done)} first replies already done, {n_todo} to generate")
        if not n_todo:
            out.close()
            continue

        with ConversationModel(model_cfg, pcfg) as cm:
            done_now, t0 = 0, time.time()
            for seed, recs in todo.items():
                for batch in chunks(recs, pcfg.chunk_size):
                    convs = [[{"role": "user", "content": r["first_question"]}] for r in batch]
                    for r, (text, finish) in zip(batch, cm.generate(convs, seed)):
                        r["first_response"] = text
                        r["first_finish_reason"] = finish
                    out.write_rows(batch)
                    done_now += len(batch)
                    rate = done_now / (time.time() - t0)
                    print(f"[{model_name}] seed {seed}: {done_now}/{n_todo} | {rate:.2f} replies/s")
        out.close()
        print(f"[{model_name}] wrote {out.path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yml", help="Path to config.yml")
    parser.add_argument("--models", nargs="*", help="Only these model names from the config")
    parser.add_argument("--models_dir", help="Load each model from <models_dir>/<name> "
                        "(local weights, e.g. on LUMI) instead of the Hugging Face Hub")
    parser.add_argument("--limit", type=int, help="Only the first N posts (overrides run.limit)")
    args = parser.parse_args()
    run(PipelineConfig(args.config, args.models, args.models_dir, args.limit))


if __name__ == "__main__":
    main()
