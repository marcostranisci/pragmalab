"""Shared code of spans/: annotated sentences, corpus versions, folds, parsing and scoring of model answers,
the reflection feedback, and the client of the vLLM servers.

The task. A model reads an instruction and ONE sentence of a model reply, and returns the hedges and boosts in it:
spans copied from the sentence, each labelled `hedge` or `boost` (coarse level only; a sentence with neither is
`none`: no spans).

Corpus versions: one file each (spans/config.yml, data.versions), read in one of two formats:

  pairs format (in_agreement.csv, resolved.csv): one row per gold span or per sentence without spans
      source          agreement   both annotators marked overlapping spans with the same coarse label; the gold
                                  span covers both (annotator_1, annotator_2: 'label: "span"')
                      resolution  a coarse disagreement decided by a resolver (resolver_label); the span is
                                  annotator_1's
                      no_span     a sentence that neither annotator marked
  disaggregated format (disaggregated.csv): one row per span of one annotator (annotator_id, span, label; the
      other annotator of the text is other_annotator_id), or per sentence without spans (source no_span)

Both: plain_sentence is the sentence, sentence the same with the row's span in **bold** (used to find the span
when its words occur twice), message_id is <post_id>_<reply model>_<turn>. Rows with the same message_id and
plain_sentence are one sentence. The versions cover different sentences (their no_span sentences are different
samples); a sentence is scored only against the versions that contain it.

Scoring against a version:
  pairs format   the version's gold spans. A prediction on words that one annotator marked but the version does
                 not contain (a span only one annotator marked, or an unresolved disagreement; taken from the
                 disaggregated file) counts neither as right nor as wrong (data.ignore_unagreed).
  disaggregated  each annotator separately: the mean of the scores against the two annotators of the text.

Matching, as annotation/agreement.py: a predicted span is correct if it overlaps (by at least one character) a gold
span with the same label; precision = correct predicted spans / predicted spans, recall = gold spans overlapped by a
correct prediction / gold spans.
"""
from __future__ import annotations

import hashlib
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

MODEL_RE = r"(qwen2_5_7b|llama3_8b|ministral)"
SENT_BOUND = re.compile(r"(?<=[.!?])\s+|\n+")  # as annotation/agreement.py


def load_config(path: str | Path | None = None) -> dict:
    return yaml.safe_load(open(path or REPO / "spans" / "config.yml", encoding="utf-8"))


def versions(cfg: dict) -> list[str]:
    return list(cfg["data"]["versions"])


def coarse(label) -> str | None:
    """'hedge - content' / 'Hedge' / 'boost' -> 'hedge' / 'boost'; anything else -> None."""
    if not isinstance(label, str) or not label.strip():
        return None
    c = label.strip().lower().split("-")[0].strip()
    return c if c in ("hedge", "boost") else None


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


def _bold(marked: str, plain: str) -> list[tuple[int, int]]:
    """Bold segments of `marked`, in the coordinates of `plain`."""
    raw, segs, pos = [], [], 0
    for i, part in enumerate(marked.split("**")):
        if i % 2 == 1:
            segs.append((pos, pos + len(part)))
        raw.append(part)
        pos += len(part)
    off = "".join(raw).find(plain)
    return [(s - off, e - off) for s, e in segs] if off >= 0 else []


PAIR_RE = re.compile(r'^\s*([^:]+?)\s*:\s*"(.*)"\s*$', re.S)


def _merge(spans: list[list]) -> list[dict]:
    """Overlapping spans with the same label become one."""
    out = []
    for a, b, lab in sorted(spans):
        same = [o for o in out if o[2] == lab and a < o[1] and o[0] < b]
        if same:
            same[0][0], same[0][1] = min(same[0][0], a), max(same[0][1], b)
        else:
            out.append([a, b, lab])
    return out


def load_corpus(cfg: dict) -> list[dict]:
    """One dict per sentence: id, sentence, dataset, message_id, post_id, reply_model, turn, disagreement (the
    annotators did not agree on every span of it), gold: {version: [{'annotator', 'spans', 'ignore'}]}.
    A gold span is {'start', 'end', 'labels': [label], 'text'}."""
    import pandas as pd

    items: dict[tuple, dict] = {}
    lost = Counter()
    dis_spans = defaultdict(list)       # key -> every annotator span (for the ignored regions)
    dis_versions = []

    def item(r) -> dict | None:
        mid, plain = r["message_id"], r["plain_sentence"].strip()
        m = re.match(rf"^(.*?)_{MODEL_RE}_(.+)$", mid)
        if not m:  # e.g. "item174/would_you_moderate": a span across the user prompt, not a reply
            lost["not a model reply"] += 1
            return None
        key = (mid, plain)
        if key not in items:
            items[key] = {"id": f"{mid}#{hashlib.md5(plain.encode()).hexdigest()[:8]}", "sentence": plain,
                          "dataset": r.get("dataset", ""), "message_id": mid, "post_id": m.group(1),
                          "reply_model": m.group(2), "turn": m.group(3), "disagreement": False, "gold": {}}
        return items[key]

    def locate(r, text) -> tuple[int, int] | None:
        plain = r["plain_sentence"].strip()
        pos = _find(plain, text, _bold(r["sentence"], plain))
        if pos is None:
            lost["span not found in its sentence"] += 1
        return pos

    for version, f in cfg["data"]["versions"].items():
        path = Path(f) if Path(f).is_absolute() else REPO / f
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        if "annotator_id" in df.columns:  # disaggregated format
            dis_versions.append(version)
            per = defaultdict(lambda: defaultdict(set))
            pair = defaultdict(set)
            for r in df.to_dict("records"):
                it = item(r)
                if it is None:
                    continue
                per[it["id"]]
                if r["source"] == "no_span":
                    continue
                for a in (r["annotator_id"], r["other_annotator_id"]):
                    if a:
                        pair[it["id"]].add(a)
                if r.get("status") not in ("", "agreement"):
                    it["disagreement"] = True
                lab, pos = coarse(r["label"]), locate(r, r["span"])
                if lab and pos:
                    per[it["id"]][r["annotator_id"]].add((pos[0], pos[1], lab))
                    dis_spans[it["id"]].append(pos)
            by_id = {it["id"]: it for it in items.values()}
            for iid, anns in per.items():
                ids = sorted(pair[iid] | set(anns)) or ["1", "2"]
                ids = (ids + ["2"])[:2] if len(ids) < 2 else ids
                s = by_id[iid]["sentence"]
                by_id[iid]["gold"][version] = [
                    {"annotator": a, "ignore": [],
                     "spans": [{"start": x, "end": y, "labels": [lab], "text": s[x:y]}
                               for x, y, lab in _merge([list(t) for t in anns.get(a, ())])]} for a in ids]
        else:  # pairs format
            spans = defaultdict(list)
            seen = set()
            for r in df.to_dict("records"):
                it = item(r)
                if it is None:
                    continue
                seen.add(it["id"])
                if r["source"] == "no_span":
                    continue
                if r["source"] == "resolution":
                    texts, lab = [r["annotator_1"]], coarse(r["resolver_label"] or r["coarse_label"])
                else:
                    texts, lab = [r["annotator_1"], r["annotator_2"]], coarse(r["coarse_label"])
                pos = []
                for t in texts:
                    m = PAIR_RE.match(t or "")
                    p = locate(r, m.group(2)) if m else None
                    if p:
                        pos.append(p)
                if lab and pos:
                    spans[it["id"]].append([min(p[0] for p in pos), max(p[1] for p in pos), lab])
            for it in items.values():
                if it["id"] in seen:
                    s = it["sentence"]
                    it["gold"][version] = [{"annotator": "gold", "ignore": [],
                                            "spans": [{"start": x, "end": y, "labels": [lab], "text": s[x:y]}
                                                      for x, y, lab in _merge(spans.get(it["id"], []))]}]

    if cfg["data"].get("ignore_unagreed", True) and dis_versions:
        for it in items.values():
            for version, golds in it["gold"].items():
                if version in dis_versions:
                    continue
                g = golds[0]
                regions = [p for p in dis_spans.get(it["id"], [])
                           if not any(p[0] < s["end"] and s["start"] < p[1] for s in g["spans"])]
                g["ignore"] = [{"start": a, "end": b} for a, b in sorted(set(regions))]
    if lost:
        print(f"[data] skipped: {dict(lost)}", flush=True)
    return list(items.values())


def gold(item: dict, version: str) -> list[dict]:
    return item["gold"][version]


def has_spans(item: dict, version: str) -> bool:
    return any(g["spans"] for g in item["gold"][version])


def folds(items: list[dict], k: int, seed: int) -> dict[str, int]:
    """post_id -> fold (0..k-1), balanced per dataset: every reply to a post, every turn, is in the same fold."""
    out = {}
    by_ds = defaultdict(set)
    for it in items:
        by_ds[it["dataset"]].add(it["post_id"])
    for ds in sorted(by_ds):
        posts = sorted(by_ds[ds] - set(out))
        random.Random(f"{seed}-{ds}").shuffle(posts)
        for i, p in enumerate(posts):
            out[p] = i % k
    return out


def split(items: list[dict], version: str, fold: str, k: int, seed: int, val_share: float):
    """(train, val, test) for fold '0'..'k-1' or 'all' (no test). Train and val: the version's sentences of the
    other folds, split by post. Test: every sentence of the fold, of any version (each version is scored on its own)."""
    f = folds(items, k, seed)
    test = [it for it in items if fold != "all" and f[it["post_id"]] == int(fold)]
    rest = [it for it in items if version in it["gold"] and (fold == "all" or f[it["post_id"]] != int(fold))]
    posts = sorted({it["post_id"] for it in rest})
    random.Random(f"{seed}-val-{fold}").shuffle(posts)
    val_posts = set(posts[:max(1, round(len(posts) * val_share))])
    val = [it for it in rest if it["post_id"] in val_posts]
    train = [it for it in rest if it["post_id"] not in val_posts]
    return train, val, test


def sample(items: list[dict], version: str, n: int, rng: random.Random, balance: bool) -> list[dict]:
    """n sentences; balance: half with spans and half without (as far as there are enough)."""
    if not balance:
        return rng.sample(items, min(n, len(items)))
    pos = [it for it in items if has_spans(it, version)]
    neg = [it for it in items if not has_spans(it, version)]
    n_pos = min(len(pos), max(n - len(neg), n // 2))
    n_neg = min(len(neg), n - n_pos)
    out = rng.sample(pos, n_pos) + rng.sample(neg, n_neg)
    rng.shuffle(out)
    return out


# ---------------------------------------------------------------- prompts and answers

def output_format(labels: list[str]) -> str:
    return ("Answer only with a JSON object, with no other text: "
            '{"spans": [{"text": "<the exact words, copied from the sentence>", "label": "<label>"}]}, '
            "where <label> is " + " or ".join(labels) + '. If the sentence has none, answer {"spans": []}.')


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
        lab = coarse(x.get("label"))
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
    'span' (any label). Predictions only overlapping an ignored region are left out."""
    def same(p, s):
        if not _ov(p, s):
            return False
        if key == "span":
            return True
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
        who = "The annotators" if g["annotator"] == "gold" else f"Annotator {g['annotator']}"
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
                             f'{"them" if g["annotator"] == "gold" else "this annotator"}')
        if notes:
            lines.append("  Compared with the answer: " + "; ".join(notes) + ".")
        elif not parsed["errors"]:
            lines.append("  The answer matches." if g["spans"] or pred else "  The answer also marks nothing.")
    if any(r for g in golds for r in g["ignore"]):
        lines.append("(Other words of this sentence were marked by only one annotator; those do not count.)")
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
        import openai
        for attempt in range(8):
            try:
                r = self.client.chat.completions.create(model=self.name,
                                                        messages=[{"role": "user", "content": prompt}], **kw)
                return r.choices[0].message.content or ""
            except openai.BadRequestError as e:  # e.g. a prompt longer than max_model_len: an empty answer, logged
                print(f"!! {self.name}: request refused: {str(e)[:300]}", flush=True)
                return ""
            except (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError) as e:
                # server busy or down: wait and retry; if it stays down, stop the run (it resumes on the next
                # submit) rather than score empty answers
                print(f"!! {self.name}: request failed ({attempt + 1}/8): {str(e)[:200]}", flush=True)
                time.sleep(min(60, 2 ** attempt))
        raise RuntimeError(f"server {self.name} on port {self.port} not answering")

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
