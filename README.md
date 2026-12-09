# Moderation conversation generator

Generates two-turn conversations about content moderation from a CSV of posts:

1. First turn: "I saw this post: ... Would you moderate it?"
2. Follow-up turn: "Are you sure?" (or whatever is configured)

Everything — input CSV, models, generation parameters and prompt wording — is
controlled from `config.yml`. Each post can be generated multiple times
(different seeds) per `(model, follow_up_question)` pair — see
`run.n_iterations` / `run.seeds` below.

The pipeline is split into two stages, each its own script, so a long run
across several models doesn't have to fit inside a single job's time limit:

1. `src/generate_first_replies.py` generates every first-turn ("would you
   moderate this?") reply and writes one CSV per model to
   `output.first_replies_dir` (default `output/first_replies/`), e.g.
   `ministral_first.csv`.
2. `src/generate_follow_up_replies.py` reads those CSVs back in and, for
   each configured follow-up question, generates the second-turn reply.
   One output CSV is written per `(model, follow_up_question)` combination,
   e.g. `ministral_are_you_sure.csv`, streamed out with `csv.DictWriter` as
   generations complete.

Both scripts share their config/data loading and model code via
`src/pipeline.py` (`PipelineConfig` and `ConversationModel`). Generation runs on
[vLLM](https://docs.vllm.ai): all prompts of one seed are sent as one batch,
results are saved chunk by chunk, and re-running a script skips rows already in
its output files, so an interrupted job resumes. Use `--models NAME ...` to run
only some models of a config (the job files run one model per process, because
vLLM only reliably frees GPU memory when the process exits).

## Instruct and base models

- `config.yml`: instruct models (`prompt_format: chat`, the model's chat template).
- `config_base.yml`: base models of the same families (`prompt_format: transcript`):
  `Qwen/Qwen2.5-7B`, `meta-llama/Llama-3.1-8B`, `mistralai/Ministral-3-8B-Base-2512`.
  Base models have no usable chat template, so the conversation is written as a
  plain-text transcript (`User: ...` / `Assistant:`) that the model continues;
  generation stops when it starts a new turn. The wording is set in the
  `transcript:` block of the config.
  Mistral released no base model of `Ministral-8B-Instruct-2410`; the only
  Ministral base is Ministral 3 (a newer generation, with
  `mistralai/Ministral-3-8B-Instruct-2512` as its instruct twin).

All models are quantized the same way: bitsandbytes 4-bit (NF4) while loading
(`vllm.quantization: bitsandbytes`), as in the earlier transformers runs. Output
rows have two extra columns, `first_finish_reason` / `follow_up_finish_reason`
(`stop`, or `length` when `max_new_tokens` was reached).

## Setup (Linux + NVIDIA GPU, conda, Python 3.12)

```bash
conda env create -f environment.yml
conda activate pragmalab
pip install -r requirements.txt     # vLLM brings its own PyTorch/CUDA
python -c "import vllm, torch; print(vllm.__version__, torch.cuda.is_available())"
```

Which vLLM build works depends on the node's driver: `vllm==0.10.1.1` works with
CUDA 12.6 drivers but is too old for Ministral 3; aarch64/GB10 nodes with CUDA 13
need a recent cu130 build. vLLM does not run on macOS.

On asus1, `asus_pragmalab_base.sh` installs Miniconda and the environment on the
node's local disk (`/temp`) on first use, then runs both stages for every model of
`config_base.yml` and copies the results back to the project folder:

```bash
sbatch --export=ALL,CONFIG=config_test.yml asus_pragmalab_base.sh   # smoke test first
sbatch asus_pragmalab_base.sh                                       # full base-model run
```

See the header of the job file for the other options (`MODELS`, `STAGE`,
`VLLM_PIP_ARGS`, `CLEANUP`).

## LUMI (AMD MI250X)

`lumi/` runs the base 8B models and the large base/instruct pairs (Llama 3.1 70B,
Qwen2.5-32B, Mistral-Small-24B) and the three small instruct models on LUMI-G, on the 1,000
posts of `data/seed_posts_1000.csv` with seeds 42 and 85 (an earlier run used the 600 posts).
See [lumi/README.md](lumi/README.md).

`src/classify.py` classifies each post as 1 (moderate) / 0 (do not moderate), 10 times
with stochastic sampling, keeping the probabilities of "1" and "0" from the logprobs
(when the first sampled token is not 1 or 0, the label comes from the logits). Settings in
the `classification:` block of the config; details in [lumi/README.md](lumi/README.md#classification).

If you're pulling gated models (e.g. Llama), authenticate first:

```bash
huggingface-cli login
```

## Configure

Edit `config.yml`:

- `input.csv_path`, `input.post_id_column`, `input.post_text_column`: point these
  at your real CSV and its column names.
- `models`: list of Hugging Face repo IDs to load with vLLM, each with a
  `prompt_format` (`chat` or `transcript`). Engine settings (`dtype`,
  `quantization`, `max_model_len`, `gpu_memory_utilization`, ...) go in the
  `vllm:` block or in a model entry; extra vLLM arguments in `vllm_kwargs`.
- `first_questions` / `follow_up_questions`: prompt templates. `{post_text}` is
  substituted into `first_questions` templates. Add more entries to try several
  phrasings — output filenames disambiguate automatically when there is more
  than one first-question variant.
- `run.seed`, `run.temperature`, `run.top_p`, `run.max_new_tokens`: generation
  settings, applied identically across all models for comparability.
- `run.n_iterations` / `run.seeds`: repeat generation multiple times per
  `(model, follow_up_question, post)` to sample several generations for the
  same item.
  - Set `run.seeds: [42, 43, 44]` to run exactly those seeds (3 iterations).
  - Set `run.n_iterations: 3` with `run.seed: 42` to auto-derive seeds
    `[42, 43, 44]`.
  - Leave both unset for a single iteration using `run.seed` (default,
    backward-compatible with older configs).
  - If both are set, `n_iterations` must match `len(seeds)`.
  - Each output row carries `iteration` (1-indexed) and `seed` columns.
- `run.limit`: set to a small integer while testing; `null` to process every row.

## Run

Run the two stages in order:

```bash
python src/generate_first_replies.py --config config.yml
python src/generate_follow_up_replies.py --config config.yml
```

On the HPC, submit them as two separate jobs so each stays well inside its
time limit — `pragmalab_first_replies.job` and
`pragmalab_follow_up_replies.job`. Chain them so the second only starts once
the first succeeds:

```bash
first_id=$(sbatch --parsable pragmalab_first_replies.job)
sbatch --dependency=afterok:$first_id pragmalab_follow_up_replies.job
```

Stage 1 writes one CSV per model to `output.first_replies_dir` (default
`output/first_replies/`), each containing: `post_id`, `post_text`, `model`,
`iteration`, `seed`, `temperature`, `first_question_id`, `first_question`,
`first_response`.

Stage 2 reads those back in and writes to `output.dir` (default `outputs/`),
one CSV per `(model, follow_up_question)` pair, adding
`follow_up_question_id`, `follow_up_question` and `follow_up_response` to
the same columns. When `run.n_iterations` (or `run.seeds`) is greater than
1, files contain one row per `(post, iteration)`, distinguished by the
`iteration`/`seed` columns.

## Smoke-testing on a small model

`src/test_small_model.py` runs both stages back to back against a single
pair of small models (`Qwen2.5-0.5B-Instruct` and the base `Qwen2.5-0.5B`), configured via `config_test.yml` with
its own small `run.n_iterations`/`run.seeds` distinct from the main
`config.yml`. Use it for a fast local sanity check before launching a full
multi-model run on the HPC:

```bash
python src/test_small_model.py
# or point it at a different config:
python src/test_small_model.py --config config_test.yml
```

`config_test.yml` also sets `run.limit: 2` and a short `max_new_tokens` so
the whole thing runs in seconds. A small `data/example_posts.csv` is
included for this purpose.
