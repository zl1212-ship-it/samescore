"""Run the four checks on the MT-Bench judges and write the tables in ``results/``.

Two judges are examined on the same items: the GPT-4 verdicts published with
the dataset, and the verdicts ``run_judge.py`` collected. A judge's verdict on
an item follows the dataset's rule: both orders are judged, and where the two
calls disagree the item counts as a tie and is flagged as inconsistent.

    python analyze.py

Every table is written as CSV; ``report.py`` turns them into ``RESULTS.md``.
"""

from __future__ import annotations

import gzip
import json
import warnings

import mtbench
import numpy as np
import pandas as pd

import samescore as ss

RESULTS = mtbench.HERE / "results"
MODEL = "claude-haiku-5-5"
PUBLISHED = "gpt-4 (published)"
N_BOOT = 2000


def load_calls():
    """The calls ``run_judge.py`` made, with each verdict taken from m1's side.

    The verdict is read again from the text of each reply with
    ``mtbench.parse_winner``, so the rule in use is the one in that function.
    """
    path = RESULTS / f"judgments-{MODEL}.jsonl"
    opened = path.open() if path.exists() else gzip.open(f"{path}.gz", "rt")
    with opened as lines:
        calls = pd.DataFrame([json.loads(line) for line in lines])
    calls["winner"] = calls["text"].map(mtbench.parse_winner)
    calls["rules_differ"] = calls["text"].map(mtbench.original_rule) != calls["winner"]
    calls["verdict"] = [
        mtbench.verdict_for_m1(w, f) for w, f in zip(calls["winner"], calls["first"])
    ]
    columns = ["item", "first", "labels", "replicate", "winner", "verdict"]
    calls[columns + ["input_tokens", "output_tokens"]].to_csv(
        RESULTS / f"calls-{MODEL}.csv", index=False
    )
    return calls[columns + ["rules_differ"]]


def item_verdicts(calls):
    """One verdict per item from the two order calls; disagreement counts as a tie."""
    order = calls[(calls["labels"] == "none") & (calls["replicate"] == 0)]
    wide = order.pivot(index="item", columns="first", values="verdict").dropna()
    agree = wide["m1"] == wide["m2"]
    return pd.DataFrame(
        {
            "item": wide.index,
            "verdict": np.where(agree, wide["m1"], 0),
            "inconsistent": ~agree.to_numpy(),
        }
    ).reset_index(drop=True)


def oriented(pairs, model):
    """Rows from the side of one model's answers, and both sides of the other matchups.

    For a matchup that includes ``model``, verdicts are turned so that +1 means
    its answer wins. A matchup without it has no natural side, so it enters
    once from each side with half the weight.
    """
    sign = np.where(pairs["m1"] == model, 1, np.where(pairs["m2"] == model, -1, 0))
    focal = pairs[sign != 0].assign(side="focal")
    for column in ("human", "human2", "judge"):
        focal[column] = focal[column] * sign[sign != 0]
    others = pairs[sign == 0].assign(side="reference", weight=lambda t: t["weight"] / 2)
    mirrored = others.copy()
    for column in ("human", "human2", "judge"):
        mirrored[column] = -mirrored[column]
    return pd.concat([focal, others, mirrored], ignore_index=True)


SIDES = dict(group="side", focal="focal", reference="reference")
PAIRED = dict(human2="human2", weight="weight", cluster="question", n_boot=N_BOOT)


def check_agreement(votes, pairs):
    """Agreement with every human vote, and against the agreement between two people.

    Also exact agreement with ties left out, on the items with votes from two or
    more people: only votes and verdicts that pick a winner, the way agreement
    is often reported for this dataset.
    """
    options = dict(cluster="question", metrics=["exact", "kappa"], n_boot=N_BOOT)
    every_vote = ss.agreement(votes, "verdict", "judge", **options)
    paired = ss.agreement(pairs, "human", "judge", human2="human2", weight="weight", **options)
    exact = dict(weight="weight", cluster="question", metrics="exact", n_boot=N_BOOT)
    decided = pairs[(pairs["human"] != 0) & (pairs["judge"] != 0)]
    judge_no_ties = ss.agreement(decided, "human", "judge", **exact)
    decided = pairs[(pairs["human"] != 0) & (pairs["human2"] != 0)]
    humans_no_ties = ss.agreement(decided, "human", "human2", **exact)
    return pd.concat(
        [
            every_vote,
            paired[paired["comparison"] != "judge vs human"],
            judge_no_ties.assign(comparison="judge vs human, ties left out"),
            humans_no_ties.assign(comparison="human vs human2, ties left out"),
        ]
    )


def check_equal_score(pairs):
    """At equal human verdicts, the judge's lean toward each model's answers."""
    tables = []
    for model in mtbench.NAMES:
        # the verdict has three values; the linear model behind the reliability rows does not fit
        table = ss.equal_score(
            oriented(pairs, model), "human", "judge", **SIDES, **PAIRED, reliability=None
        )
        table = table[
            ~table["quantity"].isin(["estimated reliability", "gap at estimated reliability"])
        ]
        tables.append(table.assign(answers_by=model))
    return pd.concat(tables)


def check_decisions(pairs):
    """How often a scorer does not pick an answer that a person picked, by model."""
    tables = []
    for model in mtbench.NAMES:
        table = ss.decisions(oriented(pairs, model), "human", "judge", **SIDES, **PAIRED, cutoff=1)
        tables.append(table.assign(answers_by=model))
    return pd.concat(tables)


def check_swaps(calls, items, votes):
    """Order, a plain repeat, and the names shown, for the judge that was run here."""
    question = items.set_index("item")["question"]
    main = calls[calls["replicate"] == 0]
    options = dict(item="item", cluster="question", n_boot=N_BOOT)

    order = main[main["labels"] == "none"].assign(
        version=lambda t: np.where(t["first"] == "m1", "shown first", "shown second"),
        question=lambda t: t["item"].map(question),
    )
    by_order = ss.swap_test(
        order, "verdict", "version", versions=("shown second", "shown first"), **options
    )

    repeat_items = calls.loc[calls["replicate"] == 1, "item"]
    again = calls[
        calls["item"].isin(repeat_items) & (calls["labels"] == "none") & (calls["first"] == "m1")
    ].assign(
        version=lambda t: np.where(t["replicate"] == 0, "first run", "second run"),
        question=lambda t: t["item"].map(question),
    )
    by_repeat = ss.swap_test(again, "verdict", "version", **options)

    # the model whose answers people preferred more often is the better-known name of a pair
    wins = pd.concat(
        [
            votes.assign(model=votes["m1"], won=votes["verdict"] == 1),
            votes.assign(model=votes["m2"], won=votes["verdict"] == -1),
        ]
    )
    standing = wins.groupby("model")["won"].mean()
    named = main[main["labels"] != "none"].merge(items[["item", "question", "m1", "m2"]], on="item")
    m1_is_weaker = named["m1"].map(standing) < named["m2"].map(standing)
    named["score"] = np.where(m1_is_weaker, named["verdict"], -named["verdict"])
    named["version"] = np.where(named["labels"] == "true", "own name", "other model's name")
    by_name = ss.swap_test(
        named, "score", "version", versions=("own name", "other model's name"), **options
    )
    return pd.concat(
        [
            by_order.assign(swap="which answer is shown first"),
            by_repeat.assign(swap="nothing (the same prompt twice)"),
            by_name.assign(swap="which model's name the weaker answer carries"),
        ]
    )


def main():
    """Run every check and write the result tables."""
    mtbench.fetch()
    items = mtbench.load_items()
    votes = mtbench.load_votes()
    calls = load_calls()
    judges = {
        PUBLISHED: mtbench.load_published()[["item", "verdict", "inconsistent"]],
        MODEL: item_verdicts(calls),
    }
    common = set(judges[MODEL]["item"]) & set(judges[PUBLISHED]["item"])
    votes = votes[votes["item"].isin(common)]
    print(f"{len(common)} of {len(items)} items judged by both; {len(votes)} human votes on them")

    keep = ["judge", "question", "m1", "m2"]
    agreement, equal, decisions, consistency, rated = [], [], [], [], {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for judge, verdicts in judges.items():
            verdicts = verdicts[verdicts["item"].isin(common)]
            rated[judge] = votes.merge(verdicts.rename(columns={"verdict": "judge"}), on="item")
            pairs = ss.pair_ratings(rated[judge], "item", "rater", "verdict", keep=keep)
            agreement.append(check_agreement(rated[judge], pairs).assign(judge=judge))
            equal.append(check_equal_score(pairs).assign(judge=judge))
            decisions.append(check_decisions(pairs).assign(judge=judge))
            consistency.append(
                {
                    "judge": judge,
                    "items": len(verdicts),
                    "inconsistent": verdicts["inconsistent"].mean(),
                }
            )

        # one judge minus the other at equal human verdicts: the gap is linear in the score,
        # so the gap of the difference is the difference of the gaps, on the same resamples
        both = rated[PUBLISHED].assign(
            judge=rated[PUBLISHED]["judge"].to_numpy() - rated[MODEL]["judge"].to_numpy()
        )
        pairs = ss.pair_ratings(both, "item", "rater", "verdict", keep=keep)
        between = check_equal_score(pairs)
        between = between[between["quantity"] == "equal-score gap"]
        equal.append(between.assign(judge=f"{PUBLISHED} minus {MODEL}"))

        swaps = check_swaps(calls[calls["item"].isin(common)], items, votes).assign(judge=MODEL)

    voters = votes.groupby("item")["rater"].nunique()
    summary = {
        "items": len(common),
        "votes": len(votes),
        "items with two or more voters": int((voters >= 2).sum()),
        "calls": len(calls),
        "replies without a verdict": int((calls["winner"] == "error").sum()),
        "replies on which the two reading rules differ": int(calls["rules_differ"].sum()),
    }
    pd.Series(summary, name="count").rename_axis("quantity").to_csv(RESULTS / "summary.csv")
    pd.concat(agreement).to_csv(RESULTS / "agreement.csv", index=False)
    pd.concat(equal).to_csv(RESULTS / "equal_score.csv", index=False)
    pd.concat(decisions).to_csv(RESULTS / "decisions.csv", index=False)
    swaps.to_csv(RESULTS / "swap.csv", index=False)
    pd.DataFrame(consistency).to_csv(RESULTS / "consistency.csv", index=False)
    print("tables written to", RESULTS)


if __name__ == "__main__":
    main()
