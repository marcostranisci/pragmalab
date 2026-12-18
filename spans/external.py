"""Hedges and boosts with external models through OpenRouter (e.g. Gemma, DeepSeek), with exactly the prompts,
answer format, parser and scores of the GEPA pipeline, with the provider settings of spans/config.yml (external:).

Runs on your own computer, next to the downloaded results ($SPANS_OUT of LUMI) and this repository:

    export OPENROUTER_API_KEY=...            # never in a file in the repo
    # 1. validation on annotated sentences, against the Qwen setups (resumable; prints the cost first):
    python spans/external.py eval --spans <spans folder> --models gemma3_27b deepseek_v3 \\
        --prompts seed resolved/qwen2_5_7b/llama3_8b disaggregated/qwen2_5_7b/llama3_8b [--top 10] [--n 2000]
    # 2. annotation of unseen sentences (spans/prepare_unseen.py) with the chosen model and prompt(s):
    python spans/external.py annotate --spans <spans folder> --models deepseek_v3 \\
        --prompts resolved/qwen2_5_7b/llama3_8b --sentences <spans folder>/unseen/sentences.csv
    # then the overlap with a Qwen setup (or between two external runs), as for the LUMI predictions:
    python spans/predict.py overlap --out <spans folder> \\
        --combos resolved/qwen2_5_7b/llama3_8b@deepseek_v3 resolved/qwen2_5_7b/llama3_8b

A prompt is <version>/<task>/<reflector> (a GEPA setup) or `seed`; --top N adds the N best setups of
analysis/combos.csv (test label F1 against in_agreement). In eval, every sentence gets the prompt of the fold it was
test sentence in (fold<k>/best_instruction.txt), so no prompt has seen the sentence, as in the Qwen results; in
annotate, the prompt of the `all` run. In eval, <version>/<task>/<reflector>:all uses the `all` prompt on every
sentence instead: exactly the prompt annotate uses (it saw ~450 annotated sentences while being optimised, so a few
of the evaluation sentences may be among them).

eval writes to <spans>/external/eval/:
  sample.csv                       the annotated sentences used (random, from the in_agreement sentences, fixed seed)
  <model>/<prompt>.jsonl           one line per sentence: id, fold, answer, spans, errors, provider, finish_reason
  results.csv                      per run (each external model x prompt, and the Qwen setups on the same sentences):
                                   P/R/F1 against each version, format failures, refusals
  pairs.csv                        per pair of runs: agreement F1, overlap spans, overlap P/R against each version
  selection.csv                    the selection rule (most precise pair overlap with recall >= --min_recall)
                                   applied on half A of the sentences (split by post), scores of the chosen pairs on
                                   half B: the unbiased estimate to report
  run_info_<models>.json           model ids, provider settings, providers that actually answered, dates
annotate writes <spans>/unseen/<prompt with __>@<model>.jsonl.

Only the sentence and the instruction are sent (no ids, no post, no metadata). Every request carries OpenRouter's
provider routing from the config (by default: no providers that store prompts or train on them); a model's optional
`only` list pins its providers, and the script then stops if another one answers. The providers that answered are
saved in run_info_<models>.json.
"""
from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import overlap, tally  # noqa: E402
from common import (build_prompt, counts, folds, load_config, load_corpus, parse_answer, prf,  # noqa: E402
                    seed_instruction, versions)


def norm(name: str) -> str:
    return "".join(c for c in str(name).lower() if c.isalnum())


class External:
    """One model on OpenRouter (OpenAI-compatible API) with the privacy routing of the config."""

    def __init__(self, name: str, ext: dict):
        from openai import OpenAI
        m = ext["models"][name]
        key = os.environ.get(ext.get("api_key_env", "OPENROUTER_API_KEY"), "").strip().strip("'\"")
        if not key:
            raise SystemExit(f"!! set {ext.get('api_key_env', 'OPENROUTER_API_KEY')} (your OpenRouter key)")
        if not key.startswith("sk-or-"):
            print(f"!! the key in ${ext.get('api_key_env', 'OPENROUTER_API_KEY')} does not look like an OpenRouter key "
                  f"(sk-or-...): it starts with {key[:5]!r}", flush=True)
        self.name, self.id = name, m["id"]
        self.only = list(m.get("only") or [])
        self.provider = dict(ext.get("provider", {}))
        if self.only:
            self.provider["only"] = self.only
        if m.get("ignore"):
            self.provider["ignore"] = list(m["ignore"])
        self.max_tokens = int(m.get("max_tokens", ext.get("max_tokens", 400)))
        self.temperature = m.get("temperature", 0.0)  # null: not sent (models that do not accept it)
        self.extra = dict(m.get("extra") or {})        # other request fields, e.g. reasoning: {effort: low}
        self.workers = int(ext.get("workers", 8))
        self.client = OpenAI(base_url=ext.get("base_url", "https://openrouter.ai/api/v1"), api_key=key,
                             timeout=float(ext.get("timeout", 120)), max_retries=2)
        self.seen = {}
        self.lock = threading.Lock()

    def chat(self, prompt: str) -> dict:
        import openai
        for attempt in range(8):
            try:
                kw = {} if self.temperature is None else {"temperature": float(self.temperature)}
                r = self.client.chat.completions.create(
                    model=self.id, messages=[{"role": "user", "content": prompt}], max_tokens=self.max_tokens,
                    extra_body={"provider": self.provider, **self.extra}, **kw)
                prov = getattr(r, "provider", None) or (r.model_extra or {}).get("provider")
                if prov and self.only and norm(prov) not in {norm(x) for x in self.only}:
                    raise SystemExit(f"!! {self.name}: answer from provider {prov!r}, not in only={self.only}: "
                                     "stopped (check the provider settings)")
                with self.lock:
                    self.seen[prov] = self.seen.get(prov, 0) + 1
                ch = r.choices[0] if r.choices else None
                return {"answer": (ch.message.content or "") if ch else "", "provider": prov,
                        "model_version": r.model, "finish_reason": ch.finish_reason if ch else None}
            except (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError,
                    openai.InternalServerError) as e:
                print(f"!! {self.name}: {type(e).__name__} ({attempt + 1}/8): {str(e)[:200]}", flush=True)
                time.sleep(min(60, 2 ** attempt))
            except (openai.AuthenticationError, openai.PermissionDeniedError, openai.NotFoundError) as e:
                if "moderation" in str(e).lower() or "flagged" in str(e).lower():
                    return {"answer": "", "provider": None, "model_version": None, "finish_reason": "refused",
                            "refusal": str(e)[:300]}
                raise SystemExit(f"!! {self.name}: {type(e).__name__}: {str(e)[:400]}")
            except openai.APIStatusError as e:  # 400, 402 (credits), 403 moderation, ...
                if e.status_code == 402:
                    raise SystemExit(f"!! {self.name}: out of credits: {str(e)[:300]}")
                print(f"!! {self.name}: refused ({e.status_code}): {str(e)[:200]}", flush=True)
                return {"answer": "", "provider": None, "model_version": None, "finish_reason": "refused",
                        "refusal": str(e)[:300]}
        raise SystemExit(f"!! {self.name}: OpenRouter not answering, stopped (rerun to resume)")


def run(model: External, jobs: list[dict], labels: list[str], path: Path, chunk: int = 200) -> None:
    """jobs: {id, sentence, instruction, fold?}; appends to path (jsonl), skipping ids already there."""
    done = set()
    if path.exists():
        done = {json.loads(line)["id"] for line in open(path)}
    todo = [j for j in jobs if j["id"] not in done]
    print(f"{model.name} / {path.stem}: {len(done)} done, {len(todo)} to do", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f, ThreadPoolExecutor(model.workers) as ex:
        for i in range(0, len(todo), chunk):
            part = todo[i:i + chunk]
            res = list(ex.map(lambda j: model.chat(build_prompt(j["instruction"], j["sentence"], labels)), part))
            for j, r in zip(part, res):
                rec = {"id": j["id"], "fold": j.get("fold"), **r, **parse_answer(r["answer"], j["sentence"], labels)}
                f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"  {model.name} / {path.stem}: {min(i + chunk, len(todo))}/{len(todo)}", flush=True)


def prompt_text(spans: Path, cfg: dict, prompt: str, fold: str) -> str:
    """The instruction of a setup for a fold ('0'..) or 'all'; 'seed' = the seed instruction the runs used."""
    if prompt == "seed":
        for p in sorted(spans.glob(f"*/*__*/{'fold' + fold if fold != 'all' else 'all'}/seed_instruction.txt")):
            return p.read_text()
        return seed_instruction(cfg)
    v, task, refl = prompt.split("/")
    d = spans / v / f"{task}__{refl}" / (f"fold{fold}" if fold != "all" else "all")
    p = d / "best_instruction.txt"
    if not p.exists():
        raise SystemExit(f"!! {p} missing")
    return p.read_text()


def top_prompts(spans: Path, n: int, version: str) -> list[str]:
    c = pd.read_csv(spans / "analysis" / "combos.csv")
    c = c[c.prompt == "best"].sort_values(f"{version}_label_f1", ascending=False).head(n)
    return [f"{r.version}/{r.task}/{r.reflector}" for r in c.itertuples()]


def fname(prompt: str) -> str:
    return prompt.replace("/", "__").replace(":all", "--all")


def qwen_reference(spans: Path, prompt: str, ids: set[str], kind: str = "best") -> dict:
    """The GEPA setup's own test predictions (its task model; kind 'best': the fold prompts, 'seed': the seed
    prompt, the same for every setup of a task model) on the given sentences."""
    if prompt == "seed":
        return {}
    if prompt.endswith(":all"):   # the 'all' prompt on the evaluation sentences, from LUMI (predict.py --dest)
        f = spans / "external" / "eval" / "lumi" / f"{prompt.removesuffix(':all').replace('/', '__')}.jsonl"
        if not f.exists():
            return {}
        preds = {}
        for line in open(f):
            r = json.loads(line)
            if r["id"] in ids:
                preds[r["id"]] = r["spans"]
        return preds
    v, task, refl = prompt.split("/")
    preds = {}
    for f in sorted((spans / v / f"{task}__{refl}").glob("fold*/test_predictions.jsonl")):
        for line in open(f):
            r = json.loads(line)
            if r["prompt"] == kind and r["id"] in ids:
                preds[r["id"]] = r["spans"]
    return preds


def score_table(runs: dict, items: list[dict], cfg: dict, meta: dict) -> pd.DataFrame:
    rows = []
    for name, preds in runs.items():
        row = {"run": name, **meta.get(name, {})}
        for v in versions(cfg):
            for key in ("label", "span"):
                p, r, f = prf(tally(preds, items, v, key))
                row.update({f"{v}_{key}_p": p, f"{v}_{key}_r": r, f"{v}_{key}_f1": f})
        rows.append(row)
    return pd.DataFrame(rows).sort_values("in_agreement_label_f1", ascending=False)


def pair_table(runs: dict, items: list[dict], cfg: dict) -> pd.DataFrame:
    vs = versions(cfg)
    rows = []
    for x, y in itertools.combinations(runs, 2):
        agree, n_ov, ov = [0, 0, 0, 0], 0, {v: [0, 0, 0, 0] for v in vs}
        for it in items:
            px, py = runs[x].get(it["id"], []), runs[y].get(it["id"], [])
            agree = [a + b for a, b in zip(agree, counts(px, {"spans": [dict(s, labels=[s["label"]]) for s in py
                                                                      if s["label"]], "ignore": []}))]
            o = overlap(px, py)
            n_ov += len(o)
            for v in vs:
                if v in it["gold"]:
                    for g in it["gold"][v]:
                        ov[v] = [a + b for a, b in zip(ov[v], counts(o, g))]
        row = {"a": x, "b": y, "agreement_f1": prf(agree)[2], "overlap_spans": n_ov}
        for v in vs:
            p, r, f = prf(ov[v])
            row.update({f"overlap_precision_{v}": p, f"overlap_recall_{v}": r, f"overlap_f1_{v}": f})
        rows.append(row)
    if not rows:  # fewer than two runs: no pairs
        return pd.DataFrame(columns=["a", "b", "agreement_f1", "overlap_spans"]
                            + [f"overlap_{m}_{v}" for v in vs for m in ("precision", "recall", "f1")])
    return pd.DataFrame(rows).sort_values("overlap_precision_in_agreement", ascending=False)


def cost_note(models: list[str], ext: dict, n_calls: int) -> None:
    print(f"== {n_calls} requests per model, {len(models)} model(s): about {n_calls * 900 / 1e6:.1f}M input and "
          f"{n_calls * 60 / 1e6:.1f}M output tokens per model (answers already saved are not sent again); check "
          f"your providers' prices. Ctrl-C now to stop; finished answers are kept.", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["eval", "annotate"])
    ap.add_argument("--spans", required=True, help="the GEPA results folder ($SPANS_OUT, downloaded)")
    ap.add_argument("--models", nargs="+", required=True, help="names under external.models in the config")
    ap.add_argument("--prompts", nargs="*", default=[], help="seed and/or <version>/<task>/<reflector>")
    ap.add_argument("--top", type=int, default=0, help="add the N best setups of analysis/combos.csv")
    ap.add_argument("--n", type=int, default=2000, help="eval: annotated sentences")
    ap.add_argument("--sentences", help="annotate: CSV with id, sentence")
    ap.add_argument("--min_recall", type=float, default=0.6,
                    help="eval: selection rule: the most precise pair overlap with at least this recall")
    ap.add_argument("--select_on", default="in_agreement", help="eval: the version the selection rule uses")
    ap.add_argument("--candidates", nargs="*", default=[],
                    help="eval: restrict the selection to runs whose name contains one of these strings (e.g. "
                         "':all@' 'seed@' for the prompts as they are deployed)")
    ap.add_argument("--deployed", action="store_true",
                    help="eval: every optimised prompt as it is used on unseen sentences (its 'all' prompt, :all), "
                         "and the selection only among those runs and the seed runs")
    ap.add_argument("--workers", type=int, help="parallel requests per model (default: external.workers, 8)")
    ap.add_argument("--no_lumi", action="store_true",
                    help="eval: leave out the LUMI predictions (...(LUMI) runs): only the OpenRouter runs")
    ap.add_argument("--config")
    ap.add_argument("--tables_only", action="store_true",
                    help="eval: no requests, only the tables from the answers already saved (incomplete runs left out)")
    ap.add_argument("--yes", action="store_true", help="do not wait 10 s after the cost note")
    a = ap.parse_intermixed_args()
    cfg = load_config(a.config)
    ext = cfg["external"]
    if a.workers:
        ext["workers"] = a.workers
    spans = Path(a.spans)
    prompts = list(dict.fromkeys(a.prompts + (top_prompts(spans, a.top, "in_agreement") if a.top else [])))
    if not prompts:
        raise SystemExit("give --prompts and/or --top")
    if a.deployed:
        prompts = list(dict.fromkeys(p if p == "seed" or p.endswith(":all") else f"{p}:all" for p in prompts))
        if "seed" not in prompts:
            prompts.insert(0, "seed")
        a.candidates = ["seed@", ":all@"]
    if a.tables_only and a.command != "eval":
        raise SystemExit("--tables_only is for eval")
    models = {} if a.tables_only else {m: External(m, ext) for m in a.models}
    labels = cfg["labels"]
    started = dt.datetime.now().isoformat(timespec="seconds")

    if a.command == "annotate":
        sents = pd.read_csv(a.sentences or spans / "unseen" / "sentences.csv", dtype=str, keep_default_na=False)
        instr = {p: prompt_text(spans, cfg, p, "all") for p in prompts}
        cost_note(a.models, ext, len(sents) * len(prompts))
        if not a.yes:
            time.sleep(10)
        for m in models.values():
            for p in prompts:
                jobs = [{"id": r["id"], "sentence": r["sentence"], "instruction": instr[p]}
                        for r in sents.to_dict("records")]
                run(m, jobs, labels, spans / "unseen" / f"{fname(p)}@{m.name}.jsonl")
        info = {"command": "annotate", "started": started, "finished": dt.datetime.now().isoformat(timespec="seconds"),
                "models": {m.name: {"id": m.id, "provider_routing": m.provider, "providers_seen": m.seen}
                           for m in models.values()}, "prompts": prompts}
        (spans / "unseen" / f"run_info_{dt.date.today()}.json").write_text(json.dumps(info, indent=1))
        print(json.dumps(info, indent=1))
        return

    # eval
    out = spans / "external" / "eval"
    out.mkdir(parents=True, exist_ok=True)
    items = load_corpus(cfg)
    fold_of = folds(items, int(cfg["folds"]), int(cfg["fold_seed"]))
    sample_csv = out / "sample.csv"
    if sample_csv.exists():  # the same sentences on every rerun
        ids = list(pd.read_csv(sample_csv, dtype=str).id)
    else:
        pool = sorted((it for it in items if "in_agreement" in it["gold"]), key=lambda it: it["id"])
        ids = [it["id"] for it in random.Random(0).sample(pool, min(a.n, len(pool)))]
        by_id = {it["id"]: it for it in items}
        pd.DataFrame([{"id": i, "fold": fold_of[by_id[i]["post_id"]], "reply_model": by_id[i]["reply_model"],
                       "sentence": by_id[i]["sentence"]} for i in ids]).to_csv(sample_csv, index=False)
    idset = set(ids)
    sub = [it for it in items if it["id"] in idset]
    k = int(cfg["folds"])
    instr = {(p, str(f)): prompt_text(spans, cfg, p.removesuffix(":all"), "all" if p.endswith(":all") else str(f))
             for p in prompts for f in range(k)}
    if not a.tables_only:
        cost_note(a.models, ext, len(sub) * len(prompts))
        if not a.yes:
            time.sleep(10)
    for m in models.values():
        for p in prompts:
            jobs = [{"id": it["id"], "sentence": it["sentence"], "fold": fold_of[it["post_id"]],
                     "instruction": instr[(p, str(fold_of[it["post_id"]]))]} for it in sub]
            run(m, jobs, labels, out / m.name / f"{fname(p)}.jsonl")

    runs, meta = {}, {}
    for m in a.models:
        for p in prompts:
            f = out / m / f"{fname(p)}.jsonl"
            recs = [json.loads(line) for line in open(f)] if f.exists() else []
            recs = [r for r in recs if r["id"] in idset]
            if len(recs) < len(idset):
                print(f"   ({m} / {p}: {len(recs)}/{len(idset)} answers, left out of the tables)")
                continue
            name = f"{p}@{m}"
            runs[name] = {r["id"]: r["spans"] for r in recs}
            meta[name] = {"model": m, "prompt": p, "n": len(recs),
                          "format_failures": sum(bool(r["errors"]) for r in recs) / max(1, len(recs)),
                          "refused": sum(r.get("finish_reason") in ("refused", "content_filter") for r in recs)
                          / max(1, len(recs)),
                          "cut_off": sum(r.get("finish_reason") == "length" for r in recs) / max(1, len(recs))}
    for p in ([] if a.no_lumi else prompts):
        if p == "seed":
            continue
        base = p.removesuffix(":all")
        task = base.split("/")[1]
        ref = qwen_reference(spans, p, idset)
        if p.endswith(":all") and 0 < len(ref) < len(idset):
            print(f"   ({p}@{task}(LUMI): {len(ref)}/{len(idset)} predictions, left out of the tables)")
            ref = {}
        if ref:
            runs[f"{p}@{task}(LUMI)"] = ref
            meta[f"{p}@{task}(LUMI)"] = {"model": task, "prompt": p, "n": len(ref)}
        if f"seed@{task}(LUMI)" not in runs:  # the task model with the seed prompt (what an 'all' run may keep)
            sref = qwen_reference(spans, base, idset, "seed")
            if len(sref) == len(idset):
                runs[f"seed@{task}(LUMI)"] = sref
                meta[f"seed@{task}(LUMI)"] = {"model": task, "prompt": "seed", "n": len(sref)}
    res = score_table(runs, sub, cfg, meta)
    res.to_csv(out / "results.csv", index=False)
    prs = pair_table(runs, sub, cfg)
    prs.to_csv(out / "pairs.csv", index=False)
    info = {"command": "eval", "started": started, "finished": dt.datetime.now().isoformat(timespec="seconds"),
            "n_sentences": len(sub), "prompts": prompts,
            "models": {m.name: {"id": m.id, "provider_routing": m.provider, "providers_seen": m.seen}
                       for m in models.values()}}
    if models:
        (out / f"run_info_{'_'.join(sorted(models))}.json").write_text(json.dumps(info, indent=1))

    pd.set_option("display.width", 250)
    cols = ["run", "n", "in_agreement_label_p", "in_agreement_label_r", "in_agreement_label_f1", "resolved_label_f1",
            "disaggregated_label_f1", "format_failures", "refused", "cut_off"]
    print(f"\n{out / 'results.csv'} ({len(sub)} annotated sentences):")
    print(res[[c for c in cols if c in res]].round(3).to_string(index=False))
    print(f"\n{out / 'pairs.csv'}: the 15 most precise overlaps (overlap recall >= 0.5):")
    pc = ["a", "b", "agreement_f1", "overlap_spans", "overlap_precision_in_agreement", "overlap_recall_in_agreement"]
    print(prs[prs.overlap_recall_in_agreement >= 0.5][pc].head(15).round(3).to_string(index=False))
    if a.candidates:
        cand = {k: v for k, v in runs.items() if any(c in k for c in a.candidates)}
        print(f"\n== selection among {len(cand)} runs matching {a.candidates}: {sorted(cand)}")
        select(cand, sub, cfg, a.select_on, a.min_recall, out)
    else:
        select(runs, sub, cfg, a.select_on, a.min_recall, out)
    print(f"\nproviders that answered: { {m.name: m.seen for m in models.values()} }")


def half(post_id: str) -> str:
    import hashlib
    return "A" if int(hashlib.md5(str(post_id).encode()).hexdigest(), 16) % 2 == 0 else "B"


def select(runs: dict, items: list[dict], cfg: dict, v: str, min_recall: float, out: Path) -> None:
    """The selection rule, fixed in advance, applied on half A of the sentences (split by post) and reported on
    half B, so the reported scores are not inflated by choosing among many candidates."""
    a = [it for it in items if half(it["post_id"]) == "A"]
    b = [it for it in items if half(it["post_id"]) == "B"]
    print(f"\n== selection on half A ({len(a)} sentences), report on half B ({len(b)}), against {v}")
    sa, sb = score_table(runs, a, cfg, {}), score_table(runs, b, cfg, {}).set_index("run")
    best = sa.iloc[0]["run"]
    print(f"single run with the best label F1 on A: {best}: A {sa.iloc[0][f'{v}_label_f1']:.3f}, "
          f"B {sb.loc[best, f'{v}_label_f1']:.3f} (P {sb.loc[best, f'{v}_label_p']:.3f}, "
          f"R {sb.loc[best, f'{v}_label_r']:.3f})")
    pa = pair_table(runs, a, cfg)
    pb = pair_table(runs, b, cfg).set_index(["a", "b"])
    ok = pa[pa[f"overlap_recall_{v}"] >= min_recall].sort_values(f"overlap_precision_{v}", ascending=False)
    rows = []
    for r in ok.head(10).itertuples():
        rb = pb.loc[(r.a, r.b)]
        rows.append({"a": r.a, "b": r.b, "A_precision": getattr(r, f"overlap_precision_{v}"),
                     "A_recall": getattr(r, f"overlap_recall_{v}"), "B_precision": rb[f"overlap_precision_{v}"],
                     "B_recall": rb[f"overlap_recall_{v}"], "B_f1": rb[f"overlap_f1_{v}"]})
    sel = pd.DataFrame(rows)
    sel.to_csv(out / "selection.csv", index=False)
    if sel.empty:
        print(f"no pair with overlap recall >= {min_recall} on A")
        return
    print(f"pairs with overlap recall >= {min_recall} on A, by precision on A; the first is the selected pair, "
          f"report its B columns ({out / 'selection.csv'}):")
    print(sel.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
