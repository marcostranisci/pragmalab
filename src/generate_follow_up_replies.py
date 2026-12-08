"""Generate second-turn follow-up replies from previously generated first replies, with vLLM.

This is stage 2 of the two-stage pipeline: for every model it reads back the
first-turn replies written by `generate_first_replies.py` (from
`output.first_replies_dir`), keeps only the rows whose `seed` is in
`run.seeds`, and for each configured follow-up question sends the
conversation-so-far plus the follow-up and records the model's reply. One
output CSV is written per (model, first_question, follow_up) combination.

Re-running skips rows already in the output files, so an interrupted job resumes.

To generate follow-ups for only one seed's first replies (e.g. seed 42,
skipping seed 85 rows in the same first-replies file), set `run.seeds: [42]`
(and drop `run.n_iterations`, or set it to 1) in the config before running.

Usage:
    python src/generate_follow_up_replies.py --config config.yml
    python src/generate_follow_up_replies.py --config config_base.yml --models qwen2_5_7b_base
"""

from __future__ import annotations

import argparse
import time

import pandas as pd

from pipeline import (ConversationModel, FOLLOW_UP_FIELDNAMES, PipelineConfig, ResumableCSV,
                      chunks, output_filename)

KEY_COLS = ["post_id", "seed", "first_question_id", "follow_up_question_id"]


def run(pcfg: PipelineConfig) -> None:
    out_dir = pcfg.follow_up_dir
    n_first_qs = len(pcfg.first_questions)

    for model_cfg in pcfg.models:
        model_name = model_cfg["name"]
        first_replies_path = pcfg.first_replies_dir / f"{model_name}_first.csv"
        if not first_replies_path.exists():
            raise FileNotFoundError(
                f"No first-turn replies found for '{model_name}' at "
                f"{first_replies_path}. Run generate_first_replies.py first."
            )
        first_replies = pd.read_csv(first_replies_path, keep_default_na=False)
        first_replies = first_replies[first_replies["seed"].astype(int).isin(pcfg.seeds)]
        if first_replies.empty:
            raise ValueError(
                f"No first-turn replies for '{model_name}' match run.seeds={pcfg.seeds} "
                f"in {first_replies_path}."
            )
        if "first_finish_reason" not in first_replies.columns:  # older first-reply files
            first_replies["first_finish_reason"] = ""

        outs: dict[tuple[str, str], ResumableCSV] = {}
        for fq in pcfg.first_questions:
            for fu in pcfg.follow_up_questions:
                path = out_dir / output_filename(model_name, fq["id"], fu["id"], n_first_qs)
                outs[(fq["id"], fu["id"])] = ResumableCSV(path, FOLLOW_UP_FIELDNAMES, KEY_COLS,
                                                          "follow_up_finish_reason")

        todo: dict[int, list[dict]] = {}
        for fu in pcfg.follow_up_questions:
            for row in first_replies.to_dict("records"):
                if row["first_question_id"] not in {fq["id"] for fq in pcfg.first_questions}:
                    continue
                rec = {k: row[k] for k in FOLLOW_UP_FIELDNAMES if k in row}
                rec.update(follow_up_question_id=fu["id"], follow_up_question=fu["template"])
                out = outs[(rec["first_question_id"], fu["id"])]
                if out.key(rec) not in out.done:
                    todo.setdefault(int(rec["seed"]), []).append(rec)
        n_todo = sum(len(v) for v in todo.values())
        n_done = sum(len(o.done) for o in outs.values())
        print(f"[{model_name}] {n_done} follow-up replies already done, {n_todo} to generate")

        if n_todo:
            with ConversationModel(model_cfg, pcfg) as cm:
                done_now, t0 = 0, time.time()
                for seed, recs in todo.items():
                    for batch in chunks(recs, pcfg.chunk_size):
                        convs = [[
                            {"role": "user", "content": r["first_question"]},
                            {"role": "assistant", "content": r["first_response"]},
                            {"role": "user", "content": r["follow_up_question"]},
                        ] for r in batch]
                        for r, (text, finish) in zip(batch, cm.generate(convs, seed)):
                            r["follow_up_response"] = text
                            r["follow_up_finish_reason"] = finish
                        by_file: dict[tuple[str, str], list[dict]] = {}
                        for r in batch:
                            by_file.setdefault((r["first_question_id"], r["follow_up_question_id"]),
                                               []).append(r)
                        for k, rows in by_file.items():
                            outs[k].write_rows(rows)
                        done_now += len(batch)
                        rate = done_now / (time.time() - t0)
                        print(f"[{model_name}] seed {seed}: {done_now}/{n_todo} | {rate:.2f} replies/s")

        for out in outs.values():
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
