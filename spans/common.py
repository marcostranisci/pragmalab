"""Shared code of spans/: annotated sentences, corpus versions, folds, parsing and scoring of model answers,
the reflection feedback, and the client of the vLLM servers.

The task. A model reads an instruction and ONE sentence of a model reply, and returns the hedges and boosts in it:
spans copied from the sentence, each with one of the labels `<hedge|boost> - <content|speaker|hearer>`.

Annotated data (data/spans/*_all_spans.csv, one row per pair of matched spans of the two annotators):
    sentence        the sentence, the row's spans in **bold** (bold is removed to get the plain sentence)
    message_id      <post_id>_<reply model>_<turn>   e.g. causal_99949_qwen2_5_7b_not_happy
    span_1, label_1 annotator 1's span and label (empty = annotator 1 marked nothing there)
    span_2, label_2 annotator 2's span and label (empty = annotator 2 marked nothing there)
A sentence without any hedge or boost is a row with all four empty. Rows with the same message_id and plain
sentence are one sentence.

Corpus versions (what a prediction is scored against):
    aggregated     spans where the two annotators agree at the coarse level (both hedge or both boost): one gold
                   span per agreeing pair, covering both annotators' spans; either annotator's fine label counts as
                   correct. Spans where they disagree (coarse) or that only one annotator marked are left out:
                   a prediction there counts neither as right nor as wrong.
    disaggregated  each annotator separately: the score is the mean of the scores against annotator 1 and against
                   annotator 2.

Matching, as annotation/agreement.py: a predicted span is correct if it overlaps (by at least one character) a gold
span with the same label; precision = correct predicted spans / predicted spans, recall = gold spans overlapped by a
correct prediction / gold spans.
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
if os.environ.get("PRAGMALAB_PYLIB"):  # LUMI: gepa installed next to the image (lumi/00b_pylib.sh)
    sys.path.append(os.environ["PRAGMALAB_PYLIB"])

VERSIONS = ("aggregated", "disaggregated")
MODEL_RE = r"(qwen2_5_7b|llama3_8b|ministral)"
SENT_BOUND = re.compile(r"(?<=[.!?])\s+|\n+")  # as annotation/agreement.py


def load_config(path: str | Path | None = None) -> dict:
    return yaml.safe_load(open(path or REPO / "spans" / "config.yml", encoding="utf-8"))


def coarse(label: str | None) -> str | None:
    return label.split(" - ")[0] if label else None


def norm_label(s) -> str | None:
    if not isinstance(s, str) or not s.strip():
        return None
    return re.sub(r"\s*-\s*", " - ", s.strip().lower())


# ---------------------------------------------------------------- data

def _find(text: str, span: str, near: list[tuple[int, int]]) -> tuple[int, int] | None:
    """Position of `span` in `text`: the occurrence overlapping a bold segment if there is one, else the first.
    Falls back to case- and whitespace-insensitive matching."""
    span = span.strip()
    if not span:
        return None
    pats = [re.escape(span),
            r"\s*".join(re.escape(c) for c in span if not c.isspace())]
    for flags in (0, re.IGNORECASE):
        for pat in pats:
            occ = [(m.start(), m.end()) for m in re.finditer(pat, text, flags)]
            if occ:
                for o in occ:
                    if any(o[0] < e and s < o[1] for s, e in near):
                        return o
                return occ[0]
    return None


def _bold(marked: str) -> tuple[str, list[tuple[int, int]]]:
    """(plain sentence, bold segments in plain coordinates)."""
    plain, segs, pos = [], [], 0
    for i, part in enumerate(marked.split("**")):
        if i % 2 == 1:
            segs.append((pos, pos + len(part)))
        plain.append(part)
        pos += len(part)
    return "".join(plain), segs


def load_sentences(files: list[str]) -> list[dict]:
    """One dict per annotated sentence: id, sentence, source, post_id, reply_model, turn, ann (annotator -> spans),
    pairs (matched spans of the two annotators)."""
    import pandas as pd

    items: dict[tuple, dict] = {}
    per_message = Counter()
    lost = Counter()
    for f in files:
        f = Path(f) if Path(f).is_absolute() else REPO / f
        df = pd.read_csv(f, dtype=str, keep_default_na=False)
        source = f.name.split("_all_spans")[0].split("_disagreement")[0]
        for r in df.to_dict("records"):
            mid = r["message_id"]
            m = re.match(rf"^(.*?)_{MODEL_RE}_(.+)$", mid)
            if not m:  # e.g. "item174/would_you_moderate": a span across the user prompt, not a reply
                lost["not a model reply"] += 1
                continue
            raw, segs = _bold(r["sentence"])
            lead = len(raw) - len(raw.lstrip())
            plain = raw.strip()
            segs = [(s - lead, e - lead) for s, e in segs]
            key = (mid, plain)
            if key not in items:
                items[key] = {"id": f"{mid}#{per_message[mid]}", "sentence": plain, "source": source,
                              "message_id": mid, "post_id": m.group(1), "reply_model": m.group(2),
                              "turn": m.group(3), "ann": {"1": set(), "2": set()}, "pairs": []}
                per_message[mid] += 1
            it = items[key]
            spans = {}
            for a in ("1", "2"):
                lab, txt = norm_label(r.get(f"label_{a}")), (r.get(f"span_{a}") or "").strip()
                if not txt or not lab:
                    spans[a] = None
                    continue
                pos = _find(plain, txt, segs)
                if pos is None:
                    lost[f"span not found in its sentence (annotator {a})"] += 1
                    spans[a] = None
                    continue
                spans[a] = (pos[0], pos[1], lab)
                it["ann"][a].add(spans[a])
            if spans["1"] or spans["2"]:
                it["pairs"].append((spans["1"], spans["2"]))
    out = []
    for it in items.values():
        it["ann"] = {a: sorted(v) for a, v in it["ann"].items()}
        out.append(it)
    if lost:
        print(f"[data] skipped: {dict(lost)}", flush=True)
    return out


def gold(item: dict, version: str) -> list[dict]:
    """Gold of one sentence. aggregated: [{'spans': [...], 'ignore': [...]}]; disaggregated: one entry per annotator.
    A gold span is {'start', 'end', 'labels' (accepted fine labels), 'text'}."""
    s = item["sentence"]

    def span(a, b, labels):
        return {"start": a, "end": b, "labels": sorted(labels), "text": s[a:b]}

    if version == "disaggregated":
        return [{"annotator": a, "spans": [span(x, y, {lab}) for x, y, lab in item["ann"][a]], "ignore": []}
                for a in ("1", "2")]
    agreed, ignore = [], []
    for p1, p2 in item["pairs"]:
        if p1 and p2 and coarse(p1[2]) == coarse(p2[2]):
            agreed.append([min(p1[0], p2[0]), max(p1[1], p2[1]), {p1[2], p2[2]}])
        else:
            for p in (p1, p2):
                if p:
                    ignore.append([p[0], p[1]])
    merged = []  # overlapping agreed spans (one span paired with two of the other annotator) are one gold span
    for a, b, labs in sorted(agreed, key=lambda x: x[0]):
        if merged and a < merged[-1][1] and coarse(next(iter(labs))) == coarse(next(iter(merged[-1][2]))):
            merged[-1][1] = max(merged[-1][1], b)
            merged[-1][2] |= labs
        else:
            merged.append([a, b, set(labs)])
    ignore = [r for r in ignore if not any(r[0] < m[1] and m[0] < r[1] for m in merged)]
    return [{"annotator": "agreed", "spans": [span(a, b, labs) for a, b, labs in merged],
             "ignore": [{"start": a, "end": b} for a, b in ignore]}]


def folds(items: list[dict], k: int, seed: int) -> dict[str, int]:
    """post_id -> fold (0..k-1), balanced per source: every reply to a post, every turn, is in the same fold."""
    out = {}
    by_source = defaultdict(set)
    for it in items:
        by_source[it["source"]].add(it["post_id"])
    for src in sorted(by_source):
        posts = sorted(by_source[src])
        random.Random(f"{seed}-{src}").shuffle(posts)
        for i, p in enumerate(posts):
            out[p] = i % k
    return out


def split(items: list[dict], fold: str, k: int, seed: int, val_share: float) -> tuple[list, list, list]:
    """(train, val, test) for fold '0'..'k-1' (test = that fold) or 'all' (no test). Train and val are split by post."""
    f = folds(items, k, seed)
    test = [it for it in items if fold != "all" and f[it["post_id"]] == int(fold)]
    rest = [it for it in items if fold == "all" or f[it["post_id"]] != int(fold)]
    posts = sorted({it["post_id"] for it in rest})
    random.Random(f"{seed}-val-{fold}").shuffle(posts)
    val_posts = set(posts[:max(1, round(len(posts) * val_share))])
    val = [it for it in rest if it["post_id"] in val_posts]
    train = [it for it in rest if it["post_id"] not in val_posts]
    return train, val, test


# ---------------------------------------------------------------- prompts and answers

def output_format(labels: list[str]) -> str:
    return ("Answer only with a JSON object, with no other text: "
            '{"spans": [{"text": "<the exact words, copied from the sentence>", "label": "<label>"}]}, '
            "where <label> is one of: " + "; ".join(labels) + '. If the sentence has none, answer {"spans": []}.')


def build_prompt(instruction: str, sentence: str, labels: list[str]) -> str:
    return f"{instruction.strip()}\n\n{output_format(labels)}\n\nSentence: \"{sentence}\""


def parse_answer(answer: str, sentence: str, labels: list[str]) -> dict:
    """Predicted spans of a model answer: {'spans': [{'start','end','label','text'}], 'errors': [...]}.
    A span that is not in the sentence or has an invalid label is kept with start = end = -1 or label None, so
    it counts as a wrong prediction."""
    errors, spans = [], []
    txt = re.sub(r"^```(?:json)?|```$", "", answer.strip(), flags=re.M).strip()
    obj = None
    for m in re.finditer(r"[\[{]", txt):
        try:
            obj, _ = json.JSONDecoder().raw_decode(txt[m.start():])
            break
        except json.JSONDecodeError:
            continue
    if obj is None:
        return {"spans": [], "errors": ["the answer is not valid JSON"]}
    raw = obj.get("spans", obj.get("hedges_and_boosts", [])) if isinstance(obj, dict) else obj
    if not isinstance(raw, list):
        return {"spans": [], "errors": ['"spans" is not a list']}
    used = []
    for x in raw:
        if not isinstance(x, dict):
            errors.append(f"not a span object: {str(x)[:60]}")
            continue
        text = str(x.get("text", x.get("span", ""))).strip().strip('"').strip()
        lab = norm_label(x.get("label"))
        if lab not in labels:
            errors.append(f'invalid label "{x.get("label")}"')
            lab = None
        pos = _find(sentence, text, []) if text else None
        if pos and pos in used:  # the same words twice: take the next occurrence if there is one
            nxt = _find(sentence[pos[1]:], text, [])
            pos = (pos[1] + nxt[0], pos[1] + nxt[1]) if nxt else pos
        if pos is None:
            errors.append(f'"{text[:60]}" is not in the sentence')
            pos = (-1, -1)
        used.append(pos)
        spans.append({"start": pos[0], "end": pos[1], "label": lab, "text": text})
    return {"spans": spans, "errors": errors}


# ---------------------------------------------------------------- scoring

def _ov(a, b) -> bool:
    return a["start"] >= 0 and a["start"] < b["end"] and b["start"] < a["end"]


def counts(pred: list[dict], g: dict, key: str = "label") -> tuple[int, int, int, int]:
    """(#pred correct, #pred, #gold found, #gold) as annotation/agreement.match_counts. key: 'label' (fine label),
    'coarse' (hedge/boost) or 'span' (any label). Predictions only overlapping an ignored region are left out."""
    def same(p, s):
        if not _ov(p, s):
            return False
        if key == "span":
            return True
        if key == "coarse":
            return coarse(p["label"]) in {coarse(x) for x in s["labels"]}
        return p["label"] in s["labels"]

    gs = g["spans"]
    pred = [p for p in pred if any(_ov(p, s) for s in gs) or not any(_ov(p, r) for r in g["ignore"])]
    return (sum(any(same(p, s) for s in gs) for p in pred), len(pred),
            sum(any(same(p, s) for p in pred) for s in gs), len(gs))


def prf(c) -> tuple[float, float, float]:
    tp_p, n_p, tp_g, n_g = c
    p = tp_p / n_p if n_p else 0.0
    r = tp_g / n_g if n_g else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def sentence_score(pred: list[dict], golds: list[dict]) -> float:
    """Score of one sentence (what GEPA maximises): F1 with fine labels, 1 if nothing is predicted and nothing is
    there; the mean over annotators for the disaggregated version."""
    out = []
    for g in golds:
        c = counts(pred, g)
        out.append(1.0 if c[1] == 0 and c[3] == 0 else prf(c)[2])
    return sum(out) / len(out)


def feedback(item: dict, golds: list[dict], parsed: dict) -> str:
    """What the reflection model reads about one sentence: what the annotators marked and how the answer differs."""
    pred = parsed["spans"]
    lines = []
    for g in golds:
        who = "The annotators (both)" if g["annotator"] == "agreed" else f"Annotator {g['annotator']}"
        marked = "; ".join(f'"{s["text"]}" ({" or ".join(s["labels"])})' for s in g["spans"]) or "nothing"
        lines.append(f"{who} marked: {marked}.")
        notes = []
        for s in g["spans"]:
            hit = [p for p in pred if _ov(p, s)]
            if not hit:
                notes.append(f'missed "{s["text"]}"')
            elif not any(p["label"] in s["labels"] for p in hit):
                notes.append(f'"{hit[0]["text"]}" labelled {hit[0]["label"]}, should be {" or ".join(s["labels"])}')
        for p in pred:
            if p["start"] >= 0 and not any(_ov(p, s) for s in g["spans"]) \
                    and not any(_ov(p, r) for r in g["ignore"]):
                notes.append(f'"{p["text"]}" ({p["label"]}) is not a hedge or boost for '
                             f'{"them" if g["annotator"] == "agreed" else "this annotator"}')
        if notes:
            lines.append("  Compared with the answer: " + "; ".join(notes) + ".")
        elif not parsed["errors"]:
            lines.append("  The answer matches." if g["spans"] or pred else "  The answer also marks nothing.")
    if any(r for g in golds for r in g["ignore"]):
        lines.append("(The annotators disagreed on other words of this sentence; those do not count.)")
    if parsed["errors"]:
        lines.append("Problems with the answer: " + "; ".join(parsed["errors"]) + ".")
    return "\n".join(lines)


# ---------------------------------------------------------------- vLLM servers (OpenAI API)

class Server:
    """One model served by `vllm serve` on localhost:<port> (lumi/05_spans.slurm)."""

    def __init__(self, name: str, port: int, workers: int = 32, timeout: float = 600):
        from openai import OpenAI
        self.name, self.port, self.workers = name, port, workers
        self.client = OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="EMPTY", timeout=timeout,
                             max_retries=3)

    def chat(self, prompt: str, **kw) -> str:
        try:
            r = self.client.chat.completions.create(model=self.name, messages=[{"role": "user", "content": prompt}],
                                                    **kw)
            return r.choices[0].message.content or ""
        except Exception as e:  # e.g. a prompt longer than max_model_len: an empty answer, logged
            print(f"!! {self.name}: request failed: {str(e)[:300]}", flush=True)
            return ""

    def chat_many(self, prompts: list[str], **kw) -> list[str]:
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(lambda p: self.chat(p, **kw), prompts))


def wait_for(servers: list[Server], timeout: float = 1800) -> None:
    import urllib.request
    t0 = time.time()
    for s in servers:
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{s.port}/health", timeout=5)
                break
            except Exception:
                if time.time() - t0 > timeout:
                    raise SystemExit(f"!! server {s.name} on port {s.port} not up after {timeout:.0f} s")
                time.sleep(10)


def servers(cfg: dict) -> dict[str, Server]:
    w = int(cfg["task"].get("workers", 32))
    return {name: Server(name, int(m["port"]), w) for name, m in cfg["models"].items()}


def predict(server: Server, instruction: str, items: list[dict], cfg: dict) -> list[dict]:
    """The task model's answers for items (each needs 'id' and 'sentence'), parsed. Greedy, deterministic."""
    labels = cfg["labels"]
    answers = server.chat_many([build_prompt(instruction, it["sentence"], labels) for it in items],
                               temperature=0.0, max_tokens=int(cfg["task"]["max_tokens"]))
    return [{"id": it["id"], "answer": a, **parse_answer(a, it["sentence"], labels)} for it, a in zip(items, answers)]


def seed_instruction(cfg: dict) -> str:
    p = Path(cfg["seed_instruction_file"])
    return (p if p.is_absolute() else REPO / p).read_text(encoding="utf-8").strip()
