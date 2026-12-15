# Hedges and boosts: GEPA prompt optimisation and silver labels

Which combination of task model, reflection model and corpus version finds the hedges and boosts in model replies
best, and which two combinations to trust together on unseen replies. Built on the GEPA setup of
forecasting-hs-detection (`mac/gepa_prompt.py`, `lumi/gepa_vllm.py`), adapted to span extraction and to a reflection
model that differs from the task model.

## The task

A model reads an instruction and **one sentence** of a model reply, and answers with the hedges and boosts in it:
`{"spans": [{"text": "<words copied from the sentence>", "label": "<label>"}]}`, with one of the two labels
`hedge` or `boost` (coarse level only; a sentence with neither is `{"spans": []}`, i.e. none). The answer format is fixed (added after the instruction); GEPA only
rewrites the instruction. The seed instruction is `spans/seed_instruction.txt`.

A predicted span is correct if it overlaps a gold span with the same label, as in `annotation/agreement.py`.
Per sentence, the score is the F1 of the spans with their labels (1 if there is nothing to find and nothing is
predicted). A span that is not in the sentence, or has a label other than hedge/boost, counts as wrong.

## Corpus versions

| version | file | sentences | gold |
|---|---|---|---|
| `in_agreement` | `data/spans/in_agreement.csv` | 8,886 | spans where the two annotators agree at the coarse level, plus sentences neither marked |
| `resolved` | `data/spans/resolved.csv` | 9,411 | the agreed spans plus the disagreements settled by a resolver |
| `disaggregated` | `data/spans/disaggregated.csv` | 29,058 | each annotator's own spans; score = mean of the F1 against annotator 1 and against annotator 2 |

Fine labels in the files (`hedge - speaker`, ...) are reduced to hedge/boost. In `in_agreement` and `resolved`, words
that only one annotator marked (and that are not in the gold) are ignored: a prediction there counts neither as right
nor as wrong. Training and selection sentences are drawn from the version's own sentences, half with spans and half
without (`balance: true`).

Every prompt is evaluated against all three versions (each on its own sentences), whichever it was optimised on.

## The grid

3 task models × 3 reflection models (`qwen2_5_7b`, `llama3_8b`, `ministral`: the 8B instruct models, the same
model included) × 3 versions = **27 combinations**. Each is optimised 4 times:

- **folds 0, 1, 2:** cross-validation by post (every reply to a post, any model, any turn, is in the same fold;
  folds balanced per dataset). GEPA uses 300 sentences of the version, from the other folds, for its reflection minibatches and 150
  sentences of held-out training posts to choose candidates; the fold itself is the test. Pooled over the folds,
  every annotated sentence is predicted once by a prompt that never saw its post.
- **all:** every post for training and selection, no test: the instruction used on unseen data.

So 108 GEPA runs, each `budget: 3000` sentences answered by the task model (`spans/config.yml`). The task model answers
greedily (temperature 0); the reflection model samples with its own defaults, as in forecasting-hs-detection.

## Choosing the pair

`spans/analyze.py` (after all cross-validation runs) writes to `$SPANS_OUT/analysis/`:

- `combos.csv`: per combination and prompt (seed or best), P/R/F1 against each version, with labels and spans only;
  macro-F1 over hedge and boost; the same on the 7,908 sentences where the annotators disagree; F1 per reply model
  and per dataset. The seed prompt's predictions are computed once per task model and fold and shared.
- `pairs.csv`: per pair of combinations, how much they agree (`agreement_f1`), and what their overlap (the spans
  both predict with the same label) would give: `overlap_precision_<version>` (share that is right according
  to that version) and `overlap_recall_<version>` (share of its gold spans the overlap finds), and whether the two
  share a task model or a version.

- `disagreement.csv`: combinations × combinations, 1 − agreement F1 on the test sentences.
- `report.md`: all of it readable: test P/R/F1 per combination against each version (pooled over the folds, and
  mean ± std over folds), span F1 without labels, macro-F1, F1 on the annotators' disagreements, the seed prompt
  per task model, means per task model and per reflection model, the disagreement matrix and the most agreeing pairs.
  Each run's own test scores are also in its `report.json` (`singularity exec $SIF python spans/runs.py summary`).

Sorted by agreement, as you planned; the precision and recall columns show whether the most agreeing pair is also
right. Then `spans/predict.py` runs the two chosen combinations (their `all` instructions) on the unseen sentences
and writes their overlap: the silver labels.

## On LUMI

```bash
cd /project/project_465003577/$USER/pragmalab && git pull && source lumi/config.sh
bash lumi/00b_pylib.sh                                 # once: gepa next to the image (no rebuild)
bash lumi/01_download_models.sh qwen2_5_7b llama3_8b ministral   # if not done yet
bash lumi/submit_spans.sh smoke                        # 27 short runs, fold 0, <= 1 h
grep -h "done\|FAILED" logs/spans-smoke-*.out; tail -25 logs/spans-smoke-*.out
bash lumi/submit_spans.sh optimize                     # the 108 runs; resubmit if cut: it resumes
bash lumi/submit_spans.sh analyze                      # login node: report.md, combos.csv, pairs.csv, disagreement.csv
bash lumi/submit_spans.sh predict in_agreement/qwen2_5_7b/llama3_8b resolved/ministral/qwen2_5_7b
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
      analysis/report.md, combos.csv, pairs.csv, disagreement.csv
      unseen/sentences.csv, unseen/<version>__<task>__<reflector>.jsonl, unseen/overlap__<a>__<b>.csv

- **Progress:** `singularity exec $SIF python spans/runs.py status --out $SPANS_OUT` (and `summary`: seed vs. best
  per run).

## Data

`data/spans/{in_agreement,resolved,disaggregated}.csv` (formats in `spans/common.py`), listed under
`data.versions` in `spans/config.yml`. Rows whose `message_id` is not a model reply (e.g.
`item174/would_you_moderate`) are skipped. The seed instruction is a placeholder until the annotation guidelines
are pasted into `spans/seed_instruction.txt`.

## External models (OpenRouter)

`spans/external.py` runs Gemma, DeepSeek or any OpenRouter model with exactly the same prompt, answer format,
parser and scores, from your own computer (`pip install openai pandas pyyaml`; key in `$OPENROUTER_API_KEY`).
`eval` scores the models on annotated sentences, each with the prompt of the fold where it was a test sentence, next to
the Qwen setups on the same sentences; `annotate` labels unseen sentences with the `all` prompts; `predict.py overlap`
then combines any two runs (`<prompt>@<model>` for external ones). Privacy: only instruction + sentence are sent;
OpenRouter's provider routing (`external:` in `spans/config.yml`) excludes providers that store or train on prompts,
asks for zero data retention and no fallbacks, and the script runs only with the providers you list per model
(`only:`), stopping if another one answers. Details: the docstring of `spans/external.py`.
