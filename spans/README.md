# Hedges and boosts: GEPA prompt optimisation and silver labels

Which combination of task model, reflection model and corpus version finds the hedges and boosts in model replies
best, and which two combinations to trust together on unseen replies. Built on the GEPA setup of
forecasting-hs-detection (`mac/gepa_prompt.py`, `lumi/gepa_vllm.py`), adapted to span extraction and to a reflection
model that differs from the task model.

## The task

A model reads an instruction and **one sentence** of a model reply, and answers with the hedges and boosts in it:
`{"spans": [{"text": "<words copied from the sentence>", "label": "<label>"}]}`, with one of the six labels
`hedge|boost - content|speaker|hearer`. The answer format is fixed (added after the instruction); GEPA only
rewrites the instruction. The seed instruction is `spans/seed_instruction.txt`.

A predicted span is correct if it overlaps a gold span with the same label, as in `annotation/agreement.py`.
Per sentence, the score is the F1 of the spans with their labels (1 if there is nothing to find and nothing is
predicted). A span that is not in the sentence, or has a label that is not one of the six, counts as wrong.

## Corpus versions

| version | gold | score |
|---|---|---|
| `aggregated` | spans where the two annotators agree on hedge vs. boost: one span covering both annotators' spans; either annotator's fine label is correct | F1 against it; predictions on spans where the annotators disagree (or that one annotator alone marked) count neither as right nor wrong |
| `disaggregated` | each annotator's own spans | mean of the F1 against annotator 1 and against annotator 2 |

Every prompt is evaluated against both versions, whichever it was optimised on.

## The grid

3 task models × 3 reflection models (`qwen2_5_7b`, `llama3_8b`, `ministral`: the 8B instruct models, the same
model included) × 2 versions = **18 combinations**. Each is optimised 4 times:

- **folds 0, 1, 2:** cross-validation by post (every reply to a post, any model, any turn, is in the same fold;
  folds balanced per source). GEPA uses 300 sentences of the other folds for its reflection minibatches and 150
  sentences of held-out training posts to choose candidates; the fold itself is the test. Pooled over the folds,
  every annotated sentence is predicted once by a prompt that never saw its post.
- **all:** every post for training and selection, no test: the instruction used on unseen data.

So 72 GEPA runs, each `budget: 3000` sentences answered by the task model (`spans/config.yml`). The task model answers
greedily (temperature 0); the reflection model samples with its own defaults, as in forecasting-hs-detection.

## Choosing the pair

`spans/analyze.py` (after all cross-validation runs) writes to `$SPANS_OUT/analysis/`:

- `combos.csv`: per combination and prompt (seed or best), P/R/F1 against both versions, with fine labels,
  hedge/boost only and spans only; macro-F1 over the six labels; the same on the 600 sentences where the annotators
  disagree; F1 per reply model and per source.
- `pairs.csv`: per pair of combinations, how much they agree (`agreement_f1`), and what their overlap (the spans
  both predict with the same label) would give: `overlap_precision` (share that the annotators agreed on),
  `overlap_precision_any` (share that at least one annotator marked), `overlap_recall` (share of the agreed spans it
  finds), and whether the two share a task model.

Sorted by agreement, as you planned; the precision and recall columns show whether the most agreeing pair is also
right. Then `spans/predict.py` runs the two chosen combinations (their `all` instructions) on the unseen sentences
and writes their overlap: the silver labels.

## On LUMI

```bash
cd /project/project_465003577/$USER/pragmalab && git pull && source lumi/config.sh
bash lumi/00b_pylib.sh                                 # once: gepa next to the image (no rebuild)
bash lumi/01_download_models.sh qwen2_5_7b llama3_8b ministral   # if not done yet
bash lumi/submit_spans.sh smoke                        # 18 short runs, fold 0, <= 1 h
grep -h "done\|FAILED" logs/spans-smoke-*.out; tail -25 logs/spans-smoke-*.out
bash lumi/submit_spans.sh optimize                     # the 72 runs; resubmit if cut: it resumes
bash lumi/submit_spans.sh analyze                      # login node: combos.csv, pairs.csv
bash lumi/submit_spans.sh predict aggregated/qwen2_5_7b/llama3_8b disaggregated/ministral/qwen2_5_7b
```

- **One job, three GCDs:** `lumi/05_spans.slurm` starts one vLLM server per model (`vllm serve`, ports in
  `spans/config.yml`), then runs `SPANS_PARALLEL=18` GEPA runs at once against them. Logs: the job's
  `logs/spans-<step>-<id>.out`, one log per run and per server in `logs/spans-<id>/`.
- **Unseen sentences:** `predict` splits the replies of a generation run into sentences as the annotated ones were
  split (`spans/prepare_unseen.py`): set `UNSEEN_OUTPUTS=$WORK/outputs_posts1000` (and `UNSEEN_MODELS` to keep some
  reply models) the first time, or put your own CSV with `id` and `sentence` at `$SPANS_OUT/unseen/sentences.csv`.
- **Outputs** (`$SPANS_OUT` = `/scratch/project_465003577/$USER/pragmalab/spans`):

      <version>/<task>__<reflector>/fold<k>|all/   seed_instruction.txt, best_instruction.txt, candidates.json,
                                                   test_predictions.jsonl, report.json, gepa/ (state)
      analysis/combos.csv, analysis/pairs.csv
      unseen/sentences.csv, unseen/<version>__<task>__<reflector>.jsonl, unseen/overlap__<a>__<b>.csv

- **Progress:** `singularity exec $SIF python spans/runs.py status --out $SPANS_OUT` (and `summary`: seed vs. best
  per run).

## Data

`data/spans/*_all_spans.csv` (format in `spans/common.py`). To use new files, replace them or list them under
`data.files` in `spans/config.yml`. A sentence with no hedges or boosts is a row whose `span_1`, `label_1`, `span_2`,
`label_2` are empty. Rows whose `message_id` is not a model reply (e.g. `item174/would_you_moderate`) are skipped.
