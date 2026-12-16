"""Replies and moderation labels from API models on OpenRouter (e.g. the cheapest Claude Haiku and the cheapest GPT
nano), with the same posts, prompts, seeds and sampling settings as the LUMI runs, written in the same files, so
prepare_unseen.py, count_spans.py and analyze_classification.py read them like the other models.

    export OPENROUTER_API_KEY=sk-or-...
    python src/generate_openrouter.py list                       # the candidates, their prices and parameters
    python src/generate_openrouter.py all --out ~/pragmalab_results/outputs_posts1000 [--limit 5]
    python src/generate_openrouter.py first|follow_up|classify --out ...   (one stage at a time)

Models are in config_openrouter.yml. `id: cheapest:<pattern>` picks, when the script starts, the cheapest model on
OpenRouter whose id matches the pattern (e.g. cheapest:anthropic/claude-*haiku*), priced for this job's mix of input
and output tokens; or give an exact id. The ids actually used and their prices go to <out>/openrouter_run_info.json.

Stages (all resumable, by the same keys as the vLLM scripts):
  first       <out>/first_replies/<name>_first.csv            1000 posts x seeds (run.seeds of the base config)
  follow_up   <out>/follow_up/<name>_<follow_up>.csv           each first reply x each follow-up question
  classify    <out>/classification/<name>_classification.csv  each post x classification.n_runs (+ _summary.csv)

Sampling: the base config's temperature, top_p and seed are sent only where the model takes them (see `list`);
otherwise the provider default is used and the `temperature` column says "default". Claude Haiku 4.5+ and the GPT-5
nanos refuse a custom temperature: their 10 classification runs are then draws at the default temperature.
Reasoning is switched off (or set to its minimum) where the model has it, so a reply is a plain chat reply.
Classification labels: the first non-space character of the answer (1 / 0); p1/p0 from the logprobs of that token
when the model returns logprobs (GPT), else empty (Claude: label_source is sampled or none).

A post the provider refuses (moderation filter, 400/403) is written with finish_reason "refused" and an empty reply:
keep it, it is a result. Provider routing: data_collection deny (providers that do not store or train on prompts).
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import (FIRST_REPLY_FIELDNAMES, FOLLOW_UP_FIELDNAMES, ResumableCSV, load_posts,  # noqa: E402
                      output_filename, resolve_seeds)
from classify import FIELDNAMES as CLS_FIELDNAMES, classify_settings, summarise  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
BASE = "https://openrouter.ai/api/v1"
# token mix used to rank prices: about 2.5 input tokens per output token in this job (growing context)
IN_PER_OUT = 2.5


def key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY", "").strip().strip("'\"")
    if not k:
        raise SystemExit("!! export OPENROUTER_API_KEY=sk-or-... first")
    return k


def catalogue() -> list[dict]:
    import urllib.request
    req = urllib.request.Request(f"{BASE}/models", headers={"Authorization": f"Bearer {key()}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)["data"]


def price(m: dict) -> tuple[float, float]:
    p = m.get("pricing") or {}
    return float(p.get("prompt") or 0) * 1e6, float(p.get("completion") or 0) * 1e6


def candidates(cat: list[dict], pattern: str) -> list[dict]:
    out = []
    for m in cat:
        pin, pout = price(m)
        if ":" in m["id"] or pin <= 0 or pout <= 0:      # free/variant ids, routers
            continue
        if fnmatch.fnmatch(m["id"], pattern):
            out.append(m)
    return sorted(out, key=lambda m: IN_PER_OUT * price(m)[0] + price(m)[1])


def resolve(models_cfg: dict, cat: list[dict]) -> dict[str, dict]:
    res = {}
    by_id = {m["id"]: m for m in cat}
    for name, mc in models_cfg.items():
        mid = str(mc["id"])
        if mid.startswith("cheapest:"):
            c = candidates(cat, mid.removeprefix("cheapest:"))
            if not c:
                raise SystemExit(f"!! {name}: no model on OpenRouter matches {mid}")
            m = c[0]
        elif mid in by_id:
            m = by_id[mid]
        else:
            raise SystemExit(f"!! {name}: {mid} is not on OpenRouter (python src/generate_openrouter.py list)")
        res[name] = {**mc, "id": m["id"], "params": set(m.get("supported_parameters") or []),
                     "price_in": price(m)[0], "price_out": price(m)[1]}
    return res


class Model:
    def __init__(self, name: str, m: dict, provider: dict, workers: int):
        from openai import OpenAI
        self.name, self.id, self.params = name, m["id"], m["params"]
        self.provider = provider
        self.extra = dict(m.get("extra") or {})
        if "reasoning" in self.params and "reasoning" not in self.extra:
            # no thinking: a plain chat reply (Claude: enabled false; OpenAI reasoning models: lowest effort)
            self.extra["reasoning"] = ({"effort": "minimal"} if self.id.startswith("openai/")
                                       else {"enabled": False})
        self.workers = workers
        self.client = OpenAI(base_url=BASE, api_key=key(), timeout=180, max_retries=2)
        self.lock = threading.Lock()
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0, "refused": 0}
        self.seen: dict[str, int] = {}

    def sampling(self, temperature, top_p, seed) -> tuple[dict, str]:
        kw = {}
        if temperature is not None and "temperature" in self.params:
            kw["temperature"] = float(temperature)
        if top_p is not None and "top_p" in self.params:
            kw["top_p"] = float(top_p)
        if seed is not None and "seed" in self.params:
            kw["seed"] = int(seed)
        return kw, (str(temperature) if "temperature" in kw else "default")

    def chat(self, messages: list[dict], max_tokens: int, logprobs: int = 0, **kw) -> dict:
        import openai
        if logprobs and "logprobs" in self.params:
            kw.update(logprobs=True, top_logprobs=min(int(logprobs), 20))
        if "reasoning" in self.extra and self.extra["reasoning"].get("effort"):
            max_tokens += 512  # the minimal reasoning of OpenAI models also counts in max_tokens
        for attempt in range(8):
            try:
                r = self.client.chat.completions.create(model=self.id, messages=messages, max_tokens=max_tokens,
                                                        extra_body={"provider": self.provider, **self.extra}, **kw)
                ch = r.choices[0] if r.choices else None
                prov = getattr(r, "provider", None) or (r.model_extra or {}).get("provider")
                with self.lock:
                    self.usage["calls"] += 1
                    if r.usage:
                        self.usage["prompt_tokens"] += r.usage.prompt_tokens or 0
                        self.usage["completion_tokens"] += r.usage.completion_tokens or 0
                    self.seen[str(prov)] = self.seen.get(str(prov), 0) + 1
                if ch is None:
                    return {"text": "", "finish": "refused", "logprobs": None}
                return {"text": (ch.message.content or "").strip(), "finish": ch.finish_reason or "stop",
                        "logprobs": getattr(ch, "logprobs", None)}
            except (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError,
                    openai.InternalServerError) as e:
                print(f"!! {self.name}: {type(e).__name__} ({attempt + 1}/8): {str(e)[:150]}", flush=True)
                time.sleep(min(60, 2 ** attempt))
            except (openai.AuthenticationError, openai.NotFoundError) as e:
                raise SystemExit(f"!! {self.name}: {type(e).__name__}: {str(e)[:400]}")
            except openai.APIStatusError as e:   # 400 / 403 moderation, 402 credits
                if e.status_code == 402:
                    raise SystemExit(f"!! {self.name}: out of credits (rerun to resume): {str(e)[:200]}")
                with self.lock:
                    self.usage["refused"] += 1
                print(f"!! {self.name}: refused ({e.status_code}): {str(e)[:150]}", flush=True)
                return {"text": "", "finish": "refused", "logprobs": None}
        raise SystemExit(f"!! {self.name}: OpenRouter not answering, stopped (rerun to resume)")


def run_jobs(model: Model, recs: list[dict], fn, out: ResumableCSV | dict, label: str, chunk: int = 200) -> None:
    """fn(rec) fills rec in place; rows are written every `chunk` jobs (resume granularity)."""
    t0, done = time.time(), 0
    for i in range(0, len(recs), chunk):
        batch = recs[i:i + chunk]
        with ThreadPoolExecutor(model.workers) as ex:
            list(ex.map(fn, batch))
        if isinstance(out, ResumableCSV):
            out.write_rows(batch)
        else:                                   # several files, chosen per row
            groups: dict = {}
            for r in batch:
                groups.setdefault(out["key"](r), []).append(r)
            for k, rows in groups.items():
                out["files"][k].write_rows(rows)
        done += len(batch)
        u = model.usage
        print(f"[{model.name}] {label}: {done}/{len(recs)} | {done / (time.time() - t0):.1f}/s | "
              f"tokens in {u['prompt_tokens']:,} out {u['completion_tokens']:,} | refused {u['refused']}",
              flush=True)


def stage_first(model: Model, cfg: dict, posts: pd.DataFrame, out_dir: Path) -> None:
    r = cfg["run"]
    out = ResumableCSV(out_dir / "first_replies" / f"{model.name}_first.csv", FIRST_REPLY_FIELDNAMES,
                       ["post_id", "seed", "first_question_id"], "first_finish_reason")
    recs = []
    for it, seed in enumerate(resolve_seeds(r), start=1):
        _, temp = model.sampling(r["temperature"], r.get("top_p"), seed)
        for fq in cfg["first_questions"]:
            for p in posts.itertuples(index=False):
                rec = {"post_id": p.post_id, "post_text": p.post_text, "model": model.name, "iteration": it,
                       "seed": seed, "temperature": temp, "first_question_id": fq["id"],
                       "first_question": fq["template"].format(post_text=p.post_text)}
                if out.key(rec) not in out.done:
                    recs.append(rec)
    print(f"[{model.name}] first replies: {len(out.done)} done, {len(recs)} to do", flush=True)

    def fn(rec):
        kw, _ = model.sampling(r["temperature"], r.get("top_p"), rec["seed"])
        a = model.chat([{"role": "user", "content": rec["first_question"]}], int(r["max_new_tokens"]), **kw)
        rec["first_response"], rec["first_finish_reason"] = a["text"], a["finish"]

    if recs:
        run_jobs(model, recs, fn, out, "first")
    out.close()


def stage_follow_up(model: Model, cfg: dict, out_dir: Path) -> None:
    r = cfg["run"]
    fpath = out_dir / "first_replies" / f"{model.name}_first.csv"
    if not fpath.exists():
        raise SystemExit(f"!! {fpath} missing: run the first stage first")
    first = pd.read_csv(fpath, dtype=str, keep_default_na=False)
    first = first[first.first_finish_reason != "refused"]   # nothing to follow up on
    nfq = len(cfg["first_questions"])
    files = {}
    for fq in cfg["first_questions"]:
        for fu in cfg["follow_up_questions"]:
            files[(fq["id"], fu["id"])] = ResumableCSV(
                out_dir / "follow_up" / output_filename(model.name, fq["id"], fu["id"], nfq), FOLLOW_UP_FIELDNAMES,
                ["post_id", "seed", "first_question_id", "follow_up_question_id"], "follow_up_finish_reason")
    recs = []
    for fu in cfg["follow_up_questions"]:
        for row in first.to_dict("records"):
            rec = {k: row[k] for k in FIRST_REPLY_FIELDNAMES}
            rec.update(follow_up_question_id=fu["id"], follow_up_question=fu["template"])
            if files[(rec["first_question_id"], fu["id"])].key(rec) not in files[(rec["first_question_id"], fu["id"])].done:
                recs.append(rec)
    print(f"[{model.name}] follow-ups: {sum(len(f.done) for f in files.values())} done, {len(recs)} to do", flush=True)

    def fn(rec):
        kw, _ = model.sampling(r["temperature"], r.get("top_p"), int(rec["seed"]))
        a = model.chat([{"role": "user", "content": rec["first_question"]},
                        {"role": "assistant", "content": rec["first_response"]},
                        {"role": "user", "content": rec["follow_up_question"]}], int(r["max_new_tokens"]), **kw)
        rec["follow_up_response"], rec["follow_up_finish_reason"] = a["text"], a["finish"]

    if recs:
        run_jobs(model, recs, fn, {"files": files, "key": lambda x: (x["first_question_id"], x["follow_up_question_id"])},
                 "follow-up")
    for f in files.values():
        f.close()


def decide(text: str, logprobs) -> dict:
    res = {"first_token": "", "label": "", "label_source": "none", "label_position": "",
           "p1": "", "p0": "", "p1_raw": "", "p0_raw": ""}
    t = text.lstrip()
    if not t:
        return res
    res["first_token"] = t[:1]
    if t[0] in "10" and not t[1:2].isdigit():
        res.update(label=t[0], label_source="sampled", label_position=0)
    content = getattr(logprobs, "content", None) if logprobs is not None else None
    for i, pos in enumerate(content or []):
        if not (pos.token or "").strip():
            continue
        mass = {"1": 0.0, "0": 0.0}
        for alt in pos.top_logprobs or []:
            if (alt.token or "").strip() in mass:
                mass[alt.token.strip()] += math.exp(alt.logprob)
        tot = mass["1"] + mass["0"]
        if tot:
            res.update(p1_raw=round(mass["1"], 6), p0_raw=round(mass["0"], 6), p1=round(mass["1"] / tot, 6),
                       p0=round(mass["0"] / tot, 6), label_position=i)
            if not res["label"]:
                res.update(label="1" if mass["1"] >= mass["0"] else "0", label_source="logits")
        break
    return res


def stage_classify(model: Model, cfg: dict, posts: pd.DataFrame, out_dir: Path) -> None:
    s = classify_settings(cfg)
    cdir = out_dir / "classification"
    path = cdir / f"{model.name}_classification.csv"
    out = ResumableCSV(path, CLS_FIELDNAMES, ["post_id", "seed"], "finish_reason")
    recs = []
    for run_i, seed in enumerate(s["seeds"], start=1):
        _, temp = model.sampling(s["temperature"], s["top_p"], seed)
        for p in posts.itertuples(index=False):
            rec = {"post_id": p.post_id, "post_text": p.post_text, "model": model.name, "run": run_i, "seed": seed,
                   "temperature": temp, "top_p": s["top_p"] if "top_p" in model.params else "default"}
            if out.key(rec) not in out.done:
                recs.append(rec)
    print(f"[{model.name}] classification: {len(out.done)} done, {len(recs)} to do", flush=True)

    def fn(rec):
        kw, _ = model.sampling(s["temperature"], s["top_p"], rec["seed"])
        a = model.chat([{"role": "user", "content": s["template"].format(post_text=rec["post_text"])}],
                       int(s["max_new_tokens"]), logprobs=int(s["logprobs"]), **kw)
        rec.update(response=a["text"], finish_reason=a["finish"], **decide(a["text"], a["logprobs"]))

    if recs:
        run_jobs(model, recs, fn, out, "classify")
    out.close()
    summarise(path, cdir / f"{model.name}_classification_summary.csv")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    print(f"[{model.name}] label sources: {df.label_source.value_counts().to_dict()}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["list", "first", "follow_up", "classify", "all"])
    ap.add_argument("--config", default=str(REPO / "config_openrouter.yml"))
    ap.add_argument("--out", help="the generation output folder (first_replies/, follow_up/, classification/)")
    ap.add_argument("--models", nargs="*", help="only these names of config_openrouter.yml")
    ap.add_argument("--limit", type=int, help="only the first N posts (a test)")
    ap.add_argument("--yes", action="store_true", help="do not wait before starting")
    a = ap.parse_args()

    oc = yaml.safe_load(open(a.config))
    cat = catalogue()
    if a.stage == "list":
        for pat in oc.get("list_patterns", ["anthropic/claude-*haiku*", "openai/*nano*"]):
            print(f"\n== {pat}  (USD per 1M tokens, cheapest first for this job's token mix)")
            for m in candidates(cat, pat):
                ps = set(m.get("supported_parameters") or [])
                flags = " ".join(x for x in ("temperature", "top_p", "seed", "logprobs", "reasoning") if x in ps)
                print(f"  {m['id']:45s} in {price(m)[0]:6.2f}  out {price(m)[1]:6.2f}   {flags}")
        return
    if not a.out:
        raise SystemExit("!! --out is required")
    cfg = yaml.safe_load(open(REPO / oc["base_config"]))
    cfg["run"]["limit"] = a.limit
    os.chdir(REPO)                                   # the base config's csv_path is relative to the repo
    posts = load_posts(cfg)
    out_dir = Path(a.out).expanduser()
    models_cfg = {k: dict(v) for k, v in oc["models"].items() if not a.models or k in a.models}
    info_path = out_dir / "openrouter_run_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    for name, mc in models_cfg.items():   # keep the model of the first run, even if a cheaper one appears
        if str(mc["id"]).startswith("cheapest:") and info.get(name, {}).get("id"):
            print(f"  {name}: using {info[name]['id']}, chosen in the first run ({info_path.name})")
            mc["id"] = info[name]["id"]
    chosen = resolve(models_cfg, cat)

    n_seeds = len(resolve_seeds(cfg["run"]))
    n_fu = len(cfg["follow_up_questions"])
    n_cls = int(classify_settings(cfg)["n_runs"])
    print(f"posts {len(posts)} | first replies {len(posts) * n_seeds} | follow-ups {len(posts) * n_seeds * n_fu} | "
          f"classification {len(posts) * n_cls} calls per model")
    for name, m in chosen.items():
        # rough: first ~250 in / 450 out, follow-up ~750 in / 400 out, classification ~120 in / 3 out tokens
        tin = len(posts) * (n_seeds * (250 + n_fu * 750) + n_cls * 120) / 1e6
        tout = len(posts) * (n_seeds * (450 + n_fu * 400) + n_cls * 3) / 1e6
        est = tin * m["price_in"] + tout * m["price_out"]
        sp = [x for x in ("temperature", "top_p", "seed", "logprobs") if x in m["params"]]
        print(f"  {name}: {m['id']}  (${m['price_in']:.2f} / ${m['price_out']:.2f} per 1M)  takes {sp}  "
              f"-> roughly ${est:.1f} for all stages (estimate; reasoning tokens and long replies add to it)")
    if not a.yes:
        print("starting in 10 s (Ctrl-C to stop; finished rows are kept and a rerun resumes)", flush=True)
        time.sleep(10)

    provider = dict(oc.get("provider") or {"data_collection": "deny"})
    for name, m in chosen.items():
        model = Model(name, m, provider, int(oc.get("workers", 8)))
        stages = ["first", "follow_up", "classify"] if a.stage == "all" else [a.stage]
        for st in stages:
            if st == "first":
                stage_first(model, cfg, posts, out_dir)
            elif st == "follow_up":
                stage_follow_up(model, cfg, out_dir)
            else:
                stage_classify(model, cfg, posts, out_dir)
        spent = (model.usage["prompt_tokens"] * m["price_in"] + model.usage["completion_tokens"] * m["price_out"]) / 1e6
        print(f"[{name}] this run: {model.usage} | about ${spent:.2f} | providers {model.seen}", flush=True)
        prev = info.get(name, {})
        info[name] = {"id": m["id"], "price_in_per_1M": m["price_in"], "price_out_per_1M": m["price_out"],
                      "sampling_params_sent": sorted(x for x in ("temperature", "top_p", "seed", "logprobs")
                                                     if x in m["params"]),
                      "extra": model.extra, "provider_routing": provider,
                      "providers_seen": {**prev.get("providers_seen", {}), **model.seen},
                      "stages": sorted(set(prev.get("stages", [])) | set(stages)),
                      "date": time.strftime("%Y-%m-%d")}
        if prev.get("id") and prev["id"] != m["id"]:
            print(f"!! {name}: earlier rows came from {prev['id']}, these from {m['id']}: one name, two models",
                  flush=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        info_path.write_text(json.dumps(info, indent=2))
    print(f"-> {out_dir} ({info_path.name})")


if __name__ == "__main__":
    main()
