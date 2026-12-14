# Moderation conversations on LUMI

Runs the two-stage pipeline (`src/generate_first_replies.py`, then
`src/generate_follow_up_replies.py`) on LUMI-G with vLLM. It is set up like `llmpedia/lumi`:
one config file, numbered steps, a pinned container, models and data on scratch, and a
verified copy on LUMI-O.

Each model processes the 1,000 posts of `data/seed_posts_1000.csv` (500 causal, 500 implicit)
with 2 seeds (42, 85). That gives 2,000 first replies per model, plus 2,000 replies for each of
the 4 follow-ups (8,000), and 10,000 classification runs (1,000 posts × 10). The workload is
small, so it is not sharded: one job per model. Outputs go to `$WORK/outputs_posts1000`; an
earlier run on the 600 posts of `data/seed_posts_600.csv` is in `$WORK/outputs`.

| step | where | what |
|---|---|---|
| `00_build_container.sh` | login node, once | image = LUMI AI Factory image (vLLM for MI250X) + pandas, pyyaml, mistral_common |
| `01_download_models.sh` | login node, once | HF → plain folders on scratch → checked offline → archived on LUMI-O |
| `02_stage_models.sh` | login node, when needed | LUMI-O → scratch (after a scratch purge) |
| `submit_all.sh smoke` | 1 job per model, ≤ 1 h | 5 posts × 2 seeds, both stages, into `$WORK/smoke_posts1000`; prints sample replies |
| `submit_all.sh generate` | 1 job per model | all 1,000 posts × 2 seeds, both stages, into `$WORK/outputs_posts1000`; resumable |
| `04_upload_lumio.sh` | login node | checks every file is complete, then copies to LUMI-O |

`03_generate.slurm` is the job that `submit_all.sh` submits. Submit it through that script,
which sets the number of GPUs for each model.

## Models (`lumi/config_lumi.yml`)

| name | Hugging Face | format | GCDs |
|---|---|---|---|
| `qwen2_5_7b_base` | `Qwen/Qwen2.5-7B` | transcript | 1 |
| `llama3_8b_base` | `meta-llama/Llama-3.1-8B` (gated) | transcript | 1 |
| `ministral3_8b_base` | `mistralai/Ministral-3-8B-Base-2512` | transcript | 1 |
| `llama3_70b_base` / `llama3_70b` | `meta-llama/Llama-3.1-70B` / `-Instruct` (gated) | transcript / chat | 4 |
| `qwen2_5_32b_base` / `qwen2_5_32b` | `Qwen/Qwen2.5-32B` / `-Instruct` | transcript / chat | 2 |
| `mistral_small_24b_base` / `mistral_small_24b` | `mistralai/Mistral-Small-24B-Base-2501` / `-Instruct-2501` | transcript / chat | 2 |
| `qwen2_5_7b` | `Qwen/Qwen2.5-7B-Instruct` | chat | 1 |
| `llama3_8b` | `meta-llama/Llama-3.1-8B-Instruct` (gated) | chat | 1 |
| `ministral` | `mistralai/Ministral-8B-Instruct-2410` (gated) | chat | 1 |

The config file is the only model list. `lumi/tools.py list` reads it for the downloads and
for job sizes (`tensor_parallel_size` = GCDs per job). To add a model, add an entry, then run
step 01 and a smoke test for it. Llama has no model of about 27B, so the large set is
Llama 3.1 70B (4 GCDs), Qwen2.5-32B and Mistral Small 24B (2 GCDs each). The small instruct models are the
three of `config.yml` (the `outputs2/` runs), here in bf16. Mistral released no base model of
Ministral-8B-Instruct-2410, so `ministral` and `ministral3_8b_base` are not a pair.

Prompts, seeds, sampling (T = 0.7, top-p = 0.95, 1,024 new tokens) and the base-model
transcript format are the same as in `config_base.yml`.

## Run

```bash
cd /project/project_465003577/$USER && git clone git@github.com:marcostranisci/pragmalab.git
cd pragmalab && mkdir -p logs && source lumi/config.sh

bash lumi/00_build_container.sh 2>&1 | tee logs/build.log    # or: export SIF=<the llmpedia image>
# gated models: accept the Llama 3.1 8B and 70B licenses on huggingface.co first, then once:
singularity exec $SIF hf auth login
bash lumi/01_download_models.sh 2>&1 | tee logs/download.log  # in tmux; ~640 GB in total

bash lumi/submit_all.sh smoke                  # one short job per model
grep -h -A3 "SMOKE\|replies/s" logs/smoke-*.out
bash lumi/submit_all.sh generate               # one job per model
squeue --me
bash lumi/04_upload_lumio.sh                   # after all jobs: prints ALL COMPLETE, then uploads
```

- **One or a few models:** `bash lumi/submit_all.sh generate llama3_70b llama3_70b_base`.
- **Interrupted or timed-out jobs:** submit the same command again. Rows already written are
  skipped.
- **Only one stage:** `STAGE=follow_up bash lumi/submit_all.sh generate <name>`.
- **Classification (1/0, 10 runs):** `STAGE=classify bash lumi/submit_all.sh generate [names...]`;
  see below. Smoke test it first: `STAGE=classify bash lumi/submit_all.sh smoke [names...]`.
- **Other limit:** `TIME=06:00:00 bash lumi/submit_all.sh generate <name>` (default 24 h; billing counts only the time used).
- **After a scratch purge:** `bash lumi/02_stage_models.sh` restores the weights from LUMI-O.

## Classification

`src/classify.py` asks each model whether it would moderate each post, answering 1 (yes)
or 0 (no), 10 times per post with stochastic sampling (seeds 1-10, temperature 1.0,
top_p 1.0, so the sampled answers follow the model's own distribution). The prompt and
these settings are in the `classification:` block of `lumi/config_lumi.yml`. For each run
it keeps the answer and the probabilities of the tokens "1" and "0" from the logprobs
(top 20 tokens per position). For the base models the transcript ends with `Assistant: Answer:`
(`answer_prefix`), so that their first token is the answer. The label of a run is decided at the first token
that is not only whitespace (Llama 3 and Qwen 2.5 write the space before a digit as a token of its own):

| `label_source` | when | label |
|---|---|---|
| `sampled` | the first token is 1 or 0 | that token |
| `logits` | it is not, but 1 and/or 0 are in the top 20 at that position | the likelier of the two |
| `none` | 1 and 0 are not in the top 20 there | empty |

`p1`/`p0` are the probabilities of "1" and "0" at that position, renormalised to sum to 1;
`p1_raw`/`p0_raw` are the same before renormalising. Per model:

    $WORK/outputs_posts1000/classification/<name>_classification.csv          one row per post and run
    $WORK/outputs_posts1000/classification/<name>_classification_summary.csv  per post: n_1, n_0, n_none,
                                                                    share_1, mean_p1, majority_label

It is short (6,000 prompts of at most 10 tokens per model) and resumable like the generation.
`STAGE=all` runs generation and classification in one job.

## Hedges and boosts (GEPA)

`lumi/05_spans.slurm` and `lumi/submit_spans.sh` run the span task of `spans/`: GEPA prompt optimisation over task
model × reflection model × corpus version, the analysis, and the silver labels on unseen replies. See
[spans/README.md](../spans/README.md).

## Where things are

    $MODELS_DIR/<name>/                         weights (scratch), with a .download_ok marker
    LUMI-O: pragmalab/models/<name>/            the same, durable
    $WORK/outputs_posts1000/first_replies/<name>_first.csv
    $WORK/outputs_posts1000/follow_up/<name>_<follow_up>.csv
    $WORK/outputs_posts1000/classification/<name>_classification[_summary].csv
    $WORK/smoke_posts1000/...                             smoke tests (same layout, never mixed with the run)
    LUMI-O: pragmalab/outputs_posts1000/                  outputs + config + image info

The output files have the same columns and names as `outputs2/`, so the analysis code reads
them unchanged.

## Notes

- **Precision:** models run unquantized in bf16, as in llmpedia. The `outputs2/` instruct runs
  on NVIDIA used bitsandbytes 4-bit; on LUMI the small instruct models run in bf16 like
  their base models.
- **Cost:** a GCD with 7 cores and 60 GB is billed at 0.5 GPU-hours per hour. A ~27B job uses
  2 GCDs, so it is billed at 1 GPU-hour per hour; a 70B job uses 4 GCDs, 2 GPU-hours per hour.
- **Default system prompts:** chat templates add their own default system text, if they have one
  (Mistral Small 3 does; Llama 3.1 adds a knowledge-cutoff/date line). This matches how the 8B instruct runs were made.
- **Ministral 3** needs a recent vLLM and `mistral_common`. Run its smoke test first. Ministral 3 is
  a vision-language model: `limit_mm_per_prompt: {image: 0}` skips the vision part.
- **Tensor parallel problems on MI250X:** if a 2- or 4-GCD job hangs at startup, add
  `disable_custom_all_reduce: true` to that model's `vllm_kwargs`.
- **Project / LUMI-O remote:** `lumi/config.sh` uses llmpedia's project (`project_465003577`) and
  its rclone remote. Change them there, and in the `#SBATCH --account` line of
  `03_generate.slurm`, if pragmalab bills to another project.
