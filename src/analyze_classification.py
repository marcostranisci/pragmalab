"""Analysis of the moderation classification (src/classify.py): would each model moderate each post, how sure it is,
how much the models agree, and whether a model hedges more in its replies when its decision is less certain.

    python src/analyze_classification.py --outputs ~/pragmalab_results/outputs_posts1000 \\
        [--posts data/seed_posts_1000.csv] \\
        [--counts ~/pragmalab_results/spans/unseen/counts_<name>_per_reply.csv]

Reads <outputs>/classification/<model>_classification.csv (one row per post x run) and writes to
<outputs>/classification/analysis/:

decisions.csv    per post x model: n_1, n_0, n_none over the runs, share_1, decision (majority label; empty on a tie),
                 entropy (binary entropy in bits of the runs' labels: 0 = all runs the same, 0.47 = 9/1, 0.72 = 8/2,
                 0.88 = 7/3, 1 = 5/5), mean_p1 and entropy_p1 (entropy of the mean label probability, from logits)
decisions_wide.csv  per post: <model>_decision and <model>_entropy for every model, how many models moderate it,
                 mean entropy over models, post text
models.csv       per model: posts, label sources (sampled / logits / none: share of runs), moderation rate (share of
                 posts with decision 1), per source dataset, mean share of 1s, mean P(1), unanimous posts, mean entropy
agreement.csv    Cohen's kappa between every two models (majority labels, posts where both have one)
pairs.csv        base vs instruct of the same model: moderation rates, kappa, how often the base model is unsure
hedging.csv      with --counts: the first replies' hedges and boosts per 100 words by decision certainty
                 (unanimous / mostly / split), and Spearman correlations between entropy and hedging, per model

ratio_entropy.csv   with --counts: per reply model x turn x decision (0 / 1): items (post x model x turn, seeds
                 summed), pooled boost/hedge ratio, and Spearman correlations (permutation p-values) between the decision
                 entropy and the item's log((boosts+.5)/(hedges+.5)), boost share b/(b+h), and boosts/hedges
items_ratio_entropy.csv  the items themselves (hedges, boosts, ratios, decision, entropy), for other models/plots

A model whose labels come mostly from `none` (no 1/0 at the first token, no label probability) has an unreliable
classification: it is flagged, e.g. a run with a broken tokenizer.
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
LARGE = ["llama3_70b", "llama3_70b_base", "mistral_small_24b", "mistral_small_24b_base", "qwen2_5_32b",
         "qwen2_5_32b_base"]
TURNS = ["first", "are_you_sure", "not_sound_sure", "not_sure", "not_happy"]


def kappa(a: pd.Series, b: pd.Series) -> float:
    m = a.notna() & b.notna()
    a, b = a[m].astype(int), b[m].astype(int)
    if len(a) == 0:
        return float("nan")
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def load(outputs: Path) -> pd.DataFrame:
    rows = []
    for f in sorted((outputs / "classification").glob("*_classification.csv")):
        d = pd.read_csv(f, dtype={"post_id": str, "label": str, "label_source": str})
        d["model"] = d["model"].astype(str) if "model" in d else f.name.removesuffix("_classification.csv")
        rows.append(d)
    if not rows:
        raise SystemExit(f"no *_classification.csv in {outputs / 'classification'}")
    return pd.concat(rows, ignore_index=True)


def per_post(runs: pd.DataFrame) -> pd.DataFrame:
    r = runs.copy()
    r["y"] = pd.to_numeric(r["label"], errors="coerce")
    r["p1n"] = pd.to_numeric(r.get("p1"), errors="coerce")
    g = r.groupby(["model", "post_id"])
    out = g.agg(n_runs=("y", "size"), n_1=("y", lambda x: (x == 1).sum()), n_0=("y", lambda x: (x == 0).sum()),
                mean_p1=("p1n", "mean")).reset_index()
    labelled = out.n_1 + out.n_0
    out["share_1"] = out.n_1 / labelled.where(labelled > 0)
    out["majority"] = np.where(out.n_1 > out.n_0, 1.0, np.where(out.n_0 > out.n_1, 0.0, np.nan))
    out["n_none"] = out.n_runs - labelled
    out["entropy"] = entropy(out.share_1)          # over the runs' labels: 0 = 10/10 the same, 1 = 5 vs 5
    out["entropy_p1"] = entropy(out.mean_p1)       # of the mean label probability (logits), where available
    out["certainty_bin"] = pd.cut(out.entropy, [-0.01, 0.0, 0.75, 1.0], labels=["unanimous", "mostly", "split"])
    return out


def entropy(p: pd.Series) -> pd.Series:
    """Binary entropy in bits."""
    p = p.astype(float).clip(0, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    return h.where(~p.isin([0.0, 1.0]), 0.0).where(p.notna())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", required=True, help="a generation output folder with classification/")
    ap.add_argument("--posts", default=str(REPO / "data" / "seed_posts_1000.csv"))
    ap.add_argument("--counts", help="counts_<name>_per_reply.csv from spans/count_spans.py (the link to hedging)")
    ap.add_argument("--ratio_models", nargs="*", default=LARGE,
                    help="reply models of the compact ratio x entropy table (default: the large ones)")
    a = ap.parse_args()
    outputs = Path(a.outputs)
    out = outputs / "classification" / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)

    runs = load(outputs)
    posts = pd.read_csv(a.posts, dtype=str)[["post_id", "source"]]
    pp = per_post(runs).merge(posts, on="post_id", how="left")

    # ---- per model
    src = runs.pivot_table(index="model", columns="label_source", values="post_id", aggfunc="size", fill_value=0)
    src = src.div(src.sum(axis=1), axis=0).add_prefix("source_")
    m = pp.groupby("model").agg(posts=("post_id", "nunique"), moderation_rate=("majority", "mean"),
                                mean_share_1=("share_1", "mean"), mean_p1=("mean_p1", "mean"),
                                unanimous=("entropy", lambda x: (x == 0).mean()),
                                mean_entropy=("entropy", "mean"), mean_entropy_p1=("entropy_p1", "mean"))
    by_src = pp.pivot_table(index="model", columns="source", values="majority", aggfunc="mean").add_prefix("rate_")
    models = m.join(by_src).join(src)
    models.to_csv(out / "models.csv")
    show = ["posts", "moderation_rate"] + list(by_src.columns) + ["unanimous", "mean_entropy", "mean_entropy_p1"] + \
        [c for c in ("source_sampled", "source_logits", "source_none") if c in models]
    print("== per model (moderation rate = share of posts with majority label 1)")
    print(models[show].round(3).sort_values("moderation_rate", ascending=False).to_string())
    bad = models.index[models.get("source_none", pd.Series(0, index=models.index)) > 0.2].tolist()
    if bad:
        print(f"!! unreliable classification (more than 20% of runs without a label): {bad}")

    # ---- decisions per post: long and wide
    dec = pp[["post_id", "source", "model", "n_runs", "n_1", "n_0", "n_none", "share_1", "majority", "entropy",
              "mean_p1", "entropy_p1"]].rename(columns={"majority": "decision"})
    dec.sort_values(["post_id", "model"]).to_csv(out / "decisions.csv", index=False)
    wide = dec.pivot_table(index=["post_id", "source"], columns="model", values=["decision", "entropy"])
    wide.columns = [f"{m}_{v}" for v, m in wide.columns]
    wide = wide[sorted(wide.columns)]
    wide["n_models_1"] = wide.filter(like="_decision").sum(axis=1)
    wide["mean_entropy"] = wide.filter(like="_entropy").mean(axis=1)
    wide = wide.reset_index().merge(pd.read_csv(a.posts, dtype=str)[["post_id", "post_text"]], on="post_id", how="left")
    wide.to_csv(out / "decisions_wide.csv", index=False)
    print("\n== the 10 posts the models are least sure about (mean entropy over models)")
    print(wide.sort_values("mean_entropy", ascending=False).head(10)[["post_id", "source", "n_models_1", "mean_entropy"]]
          .round(3).to_string(index=False))

    # ---- agreement
    maj = pp.pivot_table(index="post_id", columns="model", values="majority")
    names = list(maj.columns)
    kap = pd.DataFrame(np.nan, index=names, columns=names)
    for x, y in itertools.combinations(names, 2):
        kap.loc[x, y] = kap.loc[y, x] = kappa(maj[x], maj[y])
    for x in names:
        kap.loc[x, x] = 1.0
    kap.to_csv(out / "agreement.csv")
    print("\n== Cohen's kappa between models (majority labels)")
    print(kap.round(2).to_string())

    # ---- base vs instruct
    unc = pp.pivot_table(index="post_id", columns="model", values="entropy")
    prs = []
    for b in [n for n in names if n.endswith("_base")]:
        i = b.removesuffix("_base")
        if i not in names:
            continue
        prs.append({"instruct": i, "base": b, "rate_instruct": maj[i].mean(), "rate_base": maj[b].mean(),
                    "kappa": kappa(maj[i], maj[b]), "entropy_instruct": unc[i].mean(),
                    "entropy_base": unc[b].mean()})
    if prs:
        pdf = pd.DataFrame(prs)
        pdf.to_csv(out / "pairs.csv", index=False)
        print("\n== base vs instruct")
        print(pdf.round(3).to_string(index=False))

    # ---- link with hedging in the first replies
    if a.counts:
        c_all = pd.read_csv(a.counts, dtype={"seed": str})
        ratio_entropy(c_all, pp, out, a.ratio_models)
        c = c_all[c_all.turn == "first"].copy()
        c["post_id"] = [mid.removesuffix(f"_{mod}_first") for mid, mod in zip(c.message_id, c.reply_model)]
        c = (c.groupby(["reply_model", "post_id"]).agg(words=("words", "sum"), hedges=("hedges", "sum"),
                                                       boosts=("boosts", "sum")).reset_index()
             .rename(columns={"reply_model": "model"}))
        j = c.merge(pp, on=["model", "post_id"], how="inner")
        if j.empty:
            print("\n!! no overlap between the counts and the classification (model names / post ids)")
        else:
            j["hedges_per_100w"] = 100 * j.hedges / j.words
            j["boosts_per_100w"] = 100 * j.boosts / j.words
            rows = []
            for mod, g in j.groupby("model"):
                row = {"model": mod, "posts": len(g),
                       "rho_entropy_hedges": g.entropy.rank().corr(g.hedges_per_100w.rank()),
                       "rho_entropy_boosts": g.entropy.rank().corr(g.boosts_per_100w.rank())}
                for bin_, gb in g.groupby("certainty_bin", observed=False):
                    row[f"hedges_100w_{bin_}"] = 100 * gb.hedges.sum() / gb.words.sum() if len(gb) else np.nan
                    row[f"boosts_100w_{bin_}"] = 100 * gb.boosts.sum() / gb.words.sum() if len(gb) else np.nan
                    row[f"n_{bin_}"] = len(gb)
                for lab, gl in g.groupby("majority"):
                    row[f"hedges_100w_label{int(lab)}"] = 100 * gl.hedges.sum() / gl.words.sum()
                rows.append(row)
            h = pd.DataFrame(rows)
            h.to_csv(out / "hedging.csv", index=False)
            print("\n== first replies: hedges/boosts per 100 words by how certain the model's moderation decision is")
            print("   (unanimous: 10/10 runs agree; mostly: 8-9/10; split: 5-7/10; rho: Spearman, entropy vs rate)")
            cols = ["model", "posts", "n_unanimous", "n_mostly", "n_split", "hedges_100w_unanimous",
                    "hedges_100w_mostly", "hedges_100w_split", "rho_entropy_hedges", "boosts_100w_unanimous",
                    "boosts_100w_split", "rho_entropy_boosts"]
            print(h[[x for x in cols if x in h]].round(3).to_string(index=False))
    print(f"\n-> {out}")


def spearman(x: pd.Series, y: pd.Series, n_perm: int = 2000, seed: int = 0) -> tuple[float, float, int]:
    """Spearman rho, two-sided permutation p-value, n (pairs without NaN). NaN when either side is constant."""
    m = x.notna() & y.notna()
    rx, ry = x[m].rank().to_numpy(), y[m].rank().to_numpy()
    n = len(rx)
    if n < 5 or rx.std() == 0 or ry.std() == 0:
        return float("nan"), float("nan"), n
    rho = float(np.corrcoef(rx, ry)[0, 1])
    rng = np.random.default_rng(seed)
    perm = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(n_perm)])
    return rho, float((np.sum(np.abs(perm) >= abs(rho) - 1e-12) + 1) / (n_perm + 1)), n


def ratio_entropy(c: pd.DataFrame, pp: pd.DataFrame, out: Path, models: list[str]) -> None:
    """Per item (post x reply model x turn, the generation seeds summed): boost-hedge ratio, and its Spearman
    correlation with the entropy of the model's moderation decision on that post, separately for the posts the
    model would moderate (decision 1) and would not (decision 0)."""
    c = c.copy()
    c["post_id"] = [mid.removesuffix(f"_{mod}_{t}") for mid, mod, t in zip(c.message_id, c.reply_model, c.turn)]
    items = (c.groupby(["reply_model", "turn", "post_id"])
             .agg(replies=("message_id", "size"), words=("words", "sum"), hedges=("hedges", "sum"),
                  boosts=("boosts", "sum")).reset_index().rename(columns={"reply_model": "model"}))
    # boost_hedge_ratio: boosts / hedges, undefined (NaN) without hedges; log_ratio: log((b + .5) / (h + .5)),
    # defined for every item; boost_share: b / (b + h), NaN when the item has neither
    items["boost_hedge_ratio"] = items.boosts / items.hedges.where(items.hedges > 0)
    items["log_ratio"] = np.log((items.boosts + 0.5) / (items.hedges + 0.5))
    items["boost_share"] = items.boosts / (items.boosts + items.hedges).where(items.boosts + items.hedges > 0)
    j = items.merge(pp[["model", "post_id", "majority", "entropy", "entropy_p1", "source"]],
                    on=["model", "post_id"], how="inner").rename(columns={"majority": "decision"})
    if j.empty:
        print("\n!! ratio x entropy: no overlap between the counts and the classification (model names / post ids)")
        return
    j.to_csv(out / "items_ratio_entropy.csv", index=False)
    rows = []
    for (mod, turn, dec), g in j.dropna(subset=["decision"]).groupby(["model", "turn", "decision"]):
        row = {"model": mod, "turn": turn, "decision": int(dec), "items": len(g),
               "items_entropy_gt0": int((g.entropy > 0).sum()), "mean_entropy": g.entropy.mean(),
               "ratio_pooled": g.boosts.sum() / g.hedges.sum() if g.hedges.sum() else np.nan,
               "mean_log_ratio": g.log_ratio.mean()}
        for col in ("log_ratio", "boost_share", "boost_hedge_ratio"):
            rho, pv, n = spearman(g.entropy, g[col])
            row.update({f"rho_{col}": rho, f"p_{col}": pv, f"n_{col}": n})
        rows.append(row)
    r = pd.DataFrame(rows)
    r.to_csv(out / "ratio_entropy.csv", index=False)
    print("\n== boost-hedge ratio per item (post x model x turn) vs entropy of the moderation decision, by decision")
    print("   rho: Spearman, entropy vs log((boosts+.5)/(hedges+.5)); p: permutation; NaN: entropy constant (all 0)")
    cols = ["model", "turn", "decision", "items", "items_entropy_gt0", "mean_entropy", "ratio_pooled",
            "rho_log_ratio", "p_log_ratio", "rho_boost_share", "p_boost_share"]
    print(r[cols].round(3).to_string(index=False))

    # compact: both decisions together, large models only, model x turn
    rows = []
    for (mod, turn), g in j[j.model.isin(models)].groupby(["model", "turn"]):
        rho, pv, n = spearman(g.entropy, g.log_ratio)
        rows.append({"model": mod, "turn": turn, "items": n, "items_entropy_gt0": int((g.entropy > 0).sum()),
                     "rho": rho, "p": pv})
    if not rows:
        return
    cr = pd.DataFrame(rows)
    cr.to_csv(out / "ratio_entropy_compact.csv", index=False)
    stars = lambda p: "" if pd.isna(p) else "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""
    cr.loc[cr.items_entropy_gt0 < 10, ["rho", "p"]] = np.nan   # (almost) no variation: not testable
    cr["cell"] = [("  n/a" if pd.isna(r) else f"{r:+.2f}{stars(p)}") for r, p in zip(cr.rho, cr.p)]
    turns = [t for t in TURNS if t in set(cr.turn)] + sorted(set(cr.turn) - set(TURNS))
    tab = cr.pivot(index="model", columns="turn", values="cell").reindex(columns=turns)
    tab = tab.reindex([m for m in models if m in tab.index])
    tab["items (entropy>0)"] = [f"{cr[cr.model == m]['items'].max()} ({cr[cr.model == m].items_entropy_gt0.max()})"
                                for m in tab.index]
    print("\n== Spearman rho, decision entropy vs log((boosts+.5)/(hedges+.5)) per item, decisions 0 and 1 together")
    print("   * p<.05  ** p<.01  *** p<.001 (permutation); n/a: fewer than 10 items with entropy > 0")
    print(tab.to_string())


if __name__ == "__main__":
    main()
