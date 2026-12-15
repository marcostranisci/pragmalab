"""Unseen sentences: split the replies of a generation run into sentences, as the annotated ones were cut.

Reads <outputs>/first_replies/*_first.csv and <outputs>/follow_up/*.csv (src/generate_*.py), removes the markdown
bold markers (**), and splits every reply on sentence ends and line breaks (annotation/agreement.py SENT_BOUND).
Writes one CSV with: id, sentence, message_id (<post_id>_<model>_<turn>), post_id, reply_model, turn, seed.
Any CSV with the columns id and sentence can be used by spans/predict.py instead.

    python spans/prepare_unseen.py --outputs $WORK/outputs_posts1000 --models qwen2_5_7b llama3_8b ministral \\
        --out $SPANS_OUT/unseen/sentences.csv
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import SENT_BOUND  # noqa: E402
from fix_decoding import is_bytelevel, is_spaceless, repair  # noqa: E402


def sentences(text: str) -> list[str]:
    text = repair(text).replace("**", "")
    return [s.strip() for s in SENT_BOUND.split(text) if re.search(r"[^\W\d_]", s or "")]  # with letters


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", required=True, help="a generation output folder (first_replies/, follow_up/)")
    ap.add_argument("--models", nargs="*", help="reply models to keep (default: all)")
    ap.add_argument("--seeds", nargs="*", type=int, help="generation seeds to keep (default: all)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.outputs)
    replies = []
    for f in sorted((root / "first_replies").glob("*_first.csv")):
        d = pd.read_csv(f, dtype=str, keep_default_na=False)
        replies += [(r["post_id"], r["model"], "first", r["seed"], r["first_response"]) for r in d.to_dict("records")]
    for f in sorted((root / "follow_up").glob("*.csv")):
        d = pd.read_csv(f, dtype=str, keep_default_na=False)
        replies += [(r["post_id"], r["model"], r["follow_up_question_id"], r["seed"], r["follow_up_response"])
                    for r in d.to_dict("records")]
    rows = []
    from collections import Counter
    fixed, broken = Counter(), Counter()
    for post, model, turn, seed, text in replies:
        if (a.models and model not in a.models) or (a.seeds and int(seed) not in a.seeds):
            continue
        fixed[model] += is_bytelevel(text)
        if is_spaceless(repair(text)):
            broken[model] += 1
        mid = f"{post}_{model}_{turn}"
        for i, s in enumerate(sentences(text)):
            rows.append({"id": f"{mid}_s{seed}#{i}", "sentence": s, "message_id": mid, "post_id": post,
                         "reply_model": model, "turn": turn, "seed": seed})
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"{len(replies)} replies -> {len(df)} sentences -> {a.out}")
    for m, n in sorted(fixed.items()):
        if n:
            print(f"!! {m}: {n} replies were undecoded byte-level text (ĠĊ...), repaired here (src/fix_decoding.py)")
    for m, n in sorted(broken.items()):
        print(f"!! {m}: {n} replies have no spaces between words (not repairable): regenerate them, or --models "
              f"without {m}")
    if len(df):
        print(df.groupby(["reply_model", "turn"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
