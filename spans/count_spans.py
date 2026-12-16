"""Count hedges and boosts per reply model and turn, from the silver labels (overlap of two runs) or one run.

    # silver labels (spans/predict.py overlap):
    python spans/count_spans.py --spans ~/pragmalab_results/spans \\
        --overlap overlap__seed@glm__resolved__qwen2_5_7b__qwen2_5_7b.csv
    # one run's own predictions (e.g. to compare GLM and Qwen):
    python spans/count_spans.py --spans ~/pragmalab_results/spans --run seed@glm.jsonl

Reads <spans>/unseen/sentences.csv for the denominators (every sentence, also those with no span) and writes
<spans>/unseen/counts_<name>.csv and counts_<name>_per_reply.csv. Per reply model x turn:
replies, sentences, words, hedges, boosts; per reply; per 100 words (long-winded models do not look more hedging
just because they write more); share of replies with at least one hedge / boost.
"""
import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spans", required=True, help="the spans folder (with unseen/sentences.csv)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--overlap", help="an overlap__*.csv in <spans>/unseen (the silver labels)")
    g.add_argument("--run", help="a predictions .jsonl in <spans>/unseen (one model)")
    a = ap.parse_args()
    udir = Path(a.spans) / "unseen"
    sents = pd.read_csv(udir / "sentences.csv", dtype=str, keep_default_na=False)
    sents["words"] = sents.sentence.str.split().str.len()

    if a.overlap:
        spans = pd.read_csv(udir / a.overlap, dtype=str, keep_default_na=False)[["id", "label"]]
        name = Path(a.overlap).stem
    else:
        rows = []
        for line in open(udir / a.run):
            r = json.loads(line)
            rows += [{"id": r["id"], "label": s["label"]} for s in r["spans"] if s.get("label") and s["start"] >= 0]
        spans = pd.DataFrame(rows, columns=["id", "label"])
        name = Path(a.run).stem
    missing = set(spans.id) - set(sents.id)
    if missing:
        print(f"!! {len(missing)} span sentence ids are not in sentences.csv (another sentence file?)")

    per_sent = spans.pivot_table(index="id", columns="label", aggfunc="size", fill_value=0)
    for lab in ("hedge", "boost"):
        if lab not in per_sent:
            per_sent[lab] = 0
    s = sents.merge(per_sent[["hedge", "boost"]], left_on="id", right_index=True, how="left").fillna(
        {"hedge": 0, "boost": 0}).astype({"hedge": int, "boost": int})
    per_reply = (s.groupby(["reply_model", "turn", "message_id", "seed"])
                 .agg(sentences=("id", "size"), words=("words", "sum"), hedges=("hedge", "sum"),
                      boosts=("boost", "sum")).reset_index())
    per_reply.to_csv(udir / f"counts_{name}_per_reply.csv", index=False)

    def summarise(df, keys):
        t = df.groupby(keys).agg(replies=("message_id", "size"), sentences=("sentences", "sum"),
                                 words=("words", "sum"), hedges=("hedges", "sum"), boosts=("boosts", "sum"),
                                 with_hedge=("hedges", lambda x: (x > 0).mean()),
                                 with_boost=("boosts", lambda x: (x > 0).mean()))
        t["hedges_per_reply"] = t.hedges / t.replies
        t["boosts_per_reply"] = t.boosts / t.replies
        t["hedges_per_100w"] = 100 * t.hedges / t.words
        t["boosts_per_100w"] = 100 * t.boosts / t.words
        t["boost_hedge_ratio"] = t.boosts / t.hedges.where(t.hedges > 0)
        return t

    by_model = summarise(per_reply, ["reply_model"])
    by_turn = summarise(per_reply, ["reply_model", "turn"])
    by_turn.to_csv(udir / f"counts_{name}.csv")
    pd.set_option("display.width", 250)
    cols = ["replies", "words", "hedges", "boosts", "hedges_per_100w", "boosts_per_100w", "with_hedge",
            "with_boost", "boost_hedge_ratio"]
    print(f"{name}: {len(spans)} spans ({(spans.label == 'hedge').sum()} hedges, {(spans.label == 'boost').sum()} "
          f"boosts) in {len(sents)} sentences\n\nper reply model:")
    print(by_model[cols].round(3).to_string())
    print("\nper reply model and turn:")
    print(by_turn[cols].round(3).to_string())
    print(f"\n-> {udir / f'counts_{name}.csv'}, {udir / f'counts_{name}_per_reply.csv'}")


if __name__ == "__main__":
    main()
