"""Helpers for the LUMI scripts, run inside the container from the repository root.

    python lumi/tools.py list  [--config C] [names...]   one tab-separated line per model:
                                                       name, hf_repo_id, GPUs, prompt_format, excludes
    python lumi/tools.py check [--config C] [names...]   are all replies there? (needs PRAGMALAB_OUT)
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pipeline import PipelineConfig, load_config, output_filename  # noqa: E402


def select(models: list[dict], names: list[str]) -> list[dict]:
    known = [m["name"] for m in models]
    unknown = [n for n in names if n not in known]
    if unknown:
        sys.exit(f"!! not in the config: {unknown} (models: {' '.join(known)})")
    return [m for m in models if not names or m["name"] in names]


def cmd_list(cfg: dict, names: list[str]) -> None:
    default_tp = (cfg.get("vllm") or {}).get("tensor_parallel_size", 1)
    for m in select(cfg["models"], names):
        excl = ",".join(m.get("download_exclude") or []) or "-"
        print("\t".join([m["name"], m["hf_repo_id"], str(m.get("tensor_parallel_size", default_tp)),
                         m.get("prompt_format", "chat"), excl]))


def cmd_check(config: str, names: list[str]) -> int:
    import pandas as pd

    pcfg = PipelineConfig(config)
    n_first = len(pcfg.posts) * len(pcfg.seeds) * len(pcfg.first_questions)
    bad = 0
    for m in select(pcfg.models, names):
        files = [(pcfg.first_replies_dir / f"{m['name']}_first.csv", "first_finish_reason")]
        files += [(pcfg.follow_up_dir / output_filename(m["name"], fq["id"], fu["id"],
                                                         len(pcfg.first_questions)),
                   "follow_up_finish_reason")
                  for fq in pcfg.first_questions for fu in pcfg.follow_up_questions]
        for path, col in files:
            expected = n_first // len(pcfg.first_questions) if col.startswith("follow") else n_first
            if not path.exists():
                print(f"MISSING  {path}")
                bad += 1
                continue
            df = pd.read_csv(path, dtype=str, keep_default_na=False)
            done = (df[col] != "").sum()
            length = (df[col] == "length").sum()
            ok = done == expected and len(df) == expected
            bad += not ok
            print(f"{'OK      ' if ok else 'INCOMPLETE'} {path}: {done}/{expected} rows"
                  f"{f', {length} hit max_new_tokens' if length else ''}")
    print("ALL COMPLETE" if not bad else f"{bad} file(s) missing or incomplete")
    return 1 if bad else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("command", choices=["list", "check"])
    ap.add_argument("--config", default="lumi/config_lumi.yml")
    ap.add_argument("names", nargs="*")
    a = ap.parse_intermixed_args()   # names may come after --config
    if a.command == "list":
        cmd_list(load_config(a.config), a.names)
    else:
        sys.exit(cmd_check(a.config, a.names))


if __name__ == "__main__":
    main()
