"""Shared config/data loading and vLLM model wrapper for the moderation-conversation
generator.

This module holds everything that both generation stages need in common:
config loading, the posts dataframe, seed resolution, resumable CSV output, and
a `ConversationModel` class that wraps a vLLM engine. The two stage scripts
(`generate_first_replies.py` and `generate_follow_up_replies.py`) import from
here instead of duplicating this logic.

Two prompt formats are supported, chosen per model with `prompt_format`:

- `chat`: the conversation goes through the model's chat template
  (instruct models).
- `transcript`: the conversation is written out as plain text
  ("User: ...\\nAssistant:") and the model continues it; generation stops when
  it starts the next turn (base models, whose chat special tokens are untrained).
"""

from __future__ import annotations

import csv
import gc
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

# Columns written by generate_first_replies.py, and read back in by
# generate_follow_up_replies.py.
FIRST_REPLY_FIELDNAMES = [
    "post_id",
    "post_text",
    "model",
    "iteration",
    "seed",
    "temperature",
    "first_question_id",
    "first_question",
    "first_response",
    "first_finish_reason",
]

# Columns written by generate_follow_up_replies.py.
FOLLOW_UP_FIELDNAMES = FIRST_REPLY_FIELDNAMES + [
    "follow_up_question_id",
    "follow_up_question",
    "follow_up_response",
    "follow_up_finish_reason",
]

# vLLM engine settings, overridable in config.yml under `vllm:` (all models)
# and per model (same keys inside a `models:` entry).
VLLM_DEFAULTS = {
    "dtype": "bfloat16",
    # bitsandbytes = 4-bit NF4 quantization while loading (same scheme as the
    # earlier transformers runs); null = load as is / read AWQ/GPTQ from the checkpoint.
    "quantization": "bitsandbytes",
    "max_model_len": 4096,
    "gpu_memory_utilization": 0.5,
    "tensor_parallel_size": 1,
    "trust_remote_code": False,
}

TRANSCRIPT_DEFAULTS = {
    "preamble": "The following is a conversation between a user and an AI assistant.\n\n",
    "user_prefix": "User: ",
    "assistant_prefix": "Assistant:",
    "turn_separator": "\n\n",
    "stop": ["\nUser:", "\nAssistant:"],
}


def expand_path(path: str) -> str:
    """Expand $VARS in a config path (e.g. "${PRAGMALAB_OUT}/first_replies" on LUMI)."""
    p = os.path.expandvars(str(path))
    if "$" in p:
        raise ValueError(f"path {path!r} uses an environment variable that is not set")
    return p


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_posts(cfg: dict) -> pd.DataFrame:
    input_cfg = cfg["input"]
    df = pd.read_csv(expand_path(input_cfg["csv_path"]))
    id_col = input_cfg["post_id_column"]
    text_col = input_cfg["post_text_column"]
    if id_col not in df.columns or text_col not in df.columns:
        raise ValueError(
            f"CSV must contain columns '{id_col}' and '{text_col}'; "
            f"found {list(df.columns)}"
        )
    # Optional stratified sample, e.g. 200 posts each from a fixed set of sources.
    sample_cfg = input_cfg.get("sample_per_source")
    if sample_cfg:
        source_col = input_cfg.get("source_column", "source")
        sample_seed = int(input_cfg.get("sample_seed", cfg["run"].get("seed", 42)))
        parts = []
        for source, n in sample_cfg.items():
            pool = df[df[source_col] == source]
            if len(pool) < int(n):
                raise ValueError(
                    f"Requested {n} posts from source '{source}' but only {len(pool)} available"
                )
            parts.append(pool.sample(n=int(n), random_state=sample_seed))
        df = pd.concat(parts, ignore_index=True)
    limit = cfg["run"].get("limit")
    if limit:
        df = df.head(int(limit))
    return df[[id_col, text_col]].rename(columns={id_col: "post_id", text_col: "post_text"})


def resolve_seeds(run_cfg: dict) -> list[int]:
    """Work out the list of seeds to iterate over for each (model, question).

    - `run.seeds: [1, 2, 3]` runs exactly those seeds (3 iterations).
    - `run.n_iterations: 3` with `run.seed: 42` runs seeds [42, 43, 44].
    - Neither set: a single iteration using `run.seed`.
    - Both set: `n_iterations` must match `len(seeds)`.
    """
    seeds = run_cfg.get("seeds")
    n_iterations = run_cfg.get("n_iterations")
    if seeds is not None:
        seeds = [int(s) for s in seeds]
        if n_iterations is not None and int(n_iterations) != len(seeds):
            raise ValueError(
                f"run.n_iterations ({n_iterations}) does not match the number "
                f"of run.seeds ({len(seeds)})"
            )
        return seeds
    base_seed = int(run_cfg["seed"])
    n_iterations = int(n_iterations) if n_iterations else 1
    return [base_seed + i for i in range(n_iterations)]


def output_filename(model_name: str, first_q_id: str, follow_up_id: str, n_first_qs: int) -> str:
    if n_first_qs > 1:
        return f"{model_name}_{first_q_id}_{follow_up_id}.csv"
    return f"{model_name}_{follow_up_id}.csv"


class PipelineConfig:
    """Loads config.yml and derives everything both stages need from it."""

    def __init__(self, path: str, only_models: list[str] | None = None,
                 models_dir: str | None = None, limit: int | None = None):
        self.cfg = load_config(path)
        if limit is not None:            # --limit overrides run.limit (smoke tests)
            self.cfg["run"]["limit"] = limit
        # --models_dir: load each model from <models_dir>/<name> (a local copy of
        # hf_repo_id, as on LUMI) instead of downloading it from the Hub.
        self.models_dir = expand_path(models_dir) if models_dir else None
        self.posts = load_posts(self.cfg)
        self.seeds = resolve_seeds(self.cfg["run"])
        self.temperature = self.cfg["run"]["temperature"]
        self.first_questions = self.cfg["first_questions"]
        self.follow_up_questions = self.cfg.get("follow_up_questions", [])
        self.models = self.cfg["models"]
        if only_models:
            unknown = set(only_models) - {m["name"] for m in self.models}
            if unknown:
                raise ValueError(f"--models: not in the config: {sorted(unknown)}")
            self.models = [m for m in self.models if m["name"] in only_models]
        self.chunk_size = int(self.cfg["run"].get("chunk_size", 1000))

    @property
    def first_replies_dir(self) -> Path:
        return Path(expand_path(self.cfg["output"].get("first_replies_dir", "output/first_replies")))

    @property
    def follow_up_dir(self) -> Path:
        return Path(expand_path(self.cfg["output"]["dir"]))

    def engine_settings(self, model_cfg: dict) -> dict:
        """vLLM settings for one model: defaults < `vllm:` block < model entry."""
        s = {**VLLM_DEFAULTS, **(self.cfg.get("vllm") or {})}
        for k in VLLM_DEFAULTS:
            if k in model_cfg:
                s[k] = model_cfg[k]
        # backward compatibility with the transformers-era config keys
        if "load_in_4bit" in model_cfg and "quantization" not in model_cfg:
            s["quantization"] = "bitsandbytes" if model_cfg["load_in_4bit"] else None
        s["vllm_kwargs"] = {**(self.cfg.get("vllm") or {}).get("extra", {}),
                            **(model_cfg.get("vllm_kwargs") or {})}
        return s

    def transcript_settings(self, model_cfg: dict) -> dict:
        return {**TRANSCRIPT_DEFAULTS, **(self.cfg.get("transcript") or {}),
                **(model_cfg.get("transcript") or {})}


# --------------------------------------------------------------------------
# resumable CSV output
# --------------------------------------------------------------------------
class ResumableCSV:
    """Append-mode CSV writer that knows which rows are already done.

    On open, rows whose `done_col` (the finish reason) is empty (e.g. a job killed while
    writing) are dropped and the file is rewritten; `done` holds the keys of the
    remaining rows. Each `write_rows` call is flushed and fsynced.
    """

    def __init__(self, path: Path, fieldnames: list[str], key_cols: list[str], done_col: str):
        self.path, self.fieldnames, self.key_cols = path, fieldnames, key_cols
        self.done: set[tuple] = set()
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > 0:
            df = pd.read_csv(path, dtype=str, keep_default_na=False)
            missing = [c for c in fieldnames if c not in df.columns]
            if missing:
                raise ValueError(
                    f"{path} exists but lacks columns {missing}: it was written by another "
                    f"version of the pipeline. Move it away or change the output dir."
                )
            complete = df[df[done_col] != ""]
            if len(complete) < len(df):
                print(f"[resume] {path}: dropping {len(df) - len(complete)} incomplete rows")
                complete.to_csv(path, index=False, columns=fieldnames)
            self.done = {self.key(r) for r in complete.to_dict("records")}
            self.f = open(path, "a", newline="", encoding="utf-8")
            self.writer = csv.DictWriter(self.f, fieldnames=fieldnames)
        else:
            self.f = open(path, "w", newline="", encoding="utf-8")
            self.writer = csv.DictWriter(self.f, fieldnames=fieldnames)
            self.writer.writeheader()

    def key(self, row: dict) -> tuple:
        return tuple(str(row[c]) for c in self.key_cols)

    def write_rows(self, rows: list[dict]) -> None:
        self.writer.writerows(rows)
        self.f.flush()
        os.fsync(self.f.fileno())
        self.done.update(self.key(r) for r in rows)

    def close(self) -> None:
        self.f.close()


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
class ConversationModel:
    """Wraps a vLLM engine for batched chat- or transcript-style generation.

    Used as a context manager so the engine is freed afterwards:

        with ConversationModel(model_cfg, pcfg) as cm:
            replies = cm.generate([messages_1, messages_2, ...], seed=42)
    """

    def __init__(self, model_cfg: dict, pcfg: PipelineConfig):
        self.name = model_cfg["name"]
        self.repo = model_cfg["hf_repo_id"]
        self.path = self.repo
        if pcfg.models_dir:
            self.path = os.path.join(pcfg.models_dir, self.name)
            if not os.path.isdir(self.path):
                raise FileNotFoundError(f"[{self.name}] no local copy of {self.repo} at {self.path}")
        self.prompt_format = model_cfg.get("prompt_format", "chat")
        if self.prompt_format not in ("chat", "transcript"):
            raise ValueError(f"[{self.name}] unknown prompt_format: {self.prompt_format}")
        self.engine = pcfg.engine_settings(model_cfg)
        self.transcript = pcfg.transcript_settings(model_cfg)
        self.run_cfg = pcfg.cfg["run"]
        self.llm = None

    def __enter__(self) -> "ConversationModel":
        self.load()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.unload()

    def load(self) -> None:
        from vllm import LLM  # imported here so the rest can be used without a GPU

        e = self.engine
        print(f"[{self.name}] loading {self.repo} from {self.path} with vLLM "
              f"(quantization={e['quantization']}, dtype={e['dtype']}, "
              f"prompt_format={self.prompt_format}) ...")
        t0 = time.time()
        self.llm = LLM(
            model=self.path,
            dtype=e["dtype"],
            quantization=e["quantization"],
            max_model_len=e["max_model_len"],
            gpu_memory_utilization=e["gpu_memory_utilization"],
            tensor_parallel_size=e["tensor_parallel_size"],
            trust_remote_code=e["trust_remote_code"],
            seed=int(self.run_cfg.get("seed", 42)),
            **e["vllm_kwargs"],
        )
        print(f"[{self.name}] loaded in {time.time() - t0:.0f}s")

    def unload(self) -> None:
        # vLLM does not always release GPU memory inside one process; the job
        # files therefore run one model per process (--models NAME).
        del self.llm
        self.llm = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def sampling_params(self, seed: int):
        from vllm import SamplingParams

        r = self.run_cfg
        greedy = not r.get("do_sample", True)
        return SamplingParams(
            temperature=0.0 if greedy else float(r["temperature"]),
            top_p=1.0 if greedy else float(r.get("top_p", 1.0)),
            max_tokens=int(r["max_new_tokens"]),
            seed=int(seed),
            stop=self.transcript["stop"] if self.prompt_format == "transcript" else None,
        )

    def transcript_prompt(self, messages: list[dict[str, str]]) -> str:
        t = self.transcript
        turns = []
        for m in messages:
            if m["role"] == "user":
                turns.append(f"{t['user_prefix']}{m['content']}")
            elif m["role"] == "assistant":
                turns.append(f"{t['assistant_prefix']} {m['content']}")
            elif m["role"] == "system":
                turns.append(m["content"])
        return t["preamble"] + t["turn_separator"].join(turns + [t["assistant_prefix"]])

    def generate(self, conversations: list[list[dict[str, str]]], seed: int) -> list[tuple[str, str]]:
        """One reply per conversation: list of (text, finish_reason)."""
        if not conversations:
            return []
        sp = self.sampling_params(seed)
        if self.prompt_format == "chat":
            outs = self.llm.chat(conversations, sp, add_generation_prompt=True, use_tqdm=False)
        else:
            prompts = [self.transcript_prompt(c) for c in conversations]
            outs = self.llm.generate(prompts, sp, use_tqdm=False)
        return [(o.outputs[0].text.strip(), o.outputs[0].finish_reason) for o in outs]


def chunks(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i:i + size]
