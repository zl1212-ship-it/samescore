"""Build ``RESULTS.md`` from the tables ``analyze.py`` wrote.

    python report.py

Only numbers are filled in here; the sentences around them are fixed, so the
page can be rebuilt after a new run without anyone retyping a figure.
"""

from __future__ import annotations

import mtbench
import pandas as pd
from analyze import MODEL, PUBLISHED, RESULTS

SHORT = {PUBLISHED: "GPT-4 (published verdicts)", MODEL: "Claude Haiku 5.5 (run here)"}
BETWEEN = f"{PUBLISHED} minus {MODEL}"


def signed(x, digits=2):
    """A number with its sign; one that rounds to zero is printed without a sign."""
    text = f"{x:+.{digits}f}"
    return text[1:] if float(text) == 0 else text


def interval(row, value="estimate", percent=False, points=False):
    """Format an estimate with its interval."""
    if percent:
        return f"{row[value]:.1%} ({row['ci_low']:.1%} to {row['ci_high']:.1%})"
    if points:
        low, high = signed(100 * row["ci_low"], 1), signed(100 * row["ci_high"], 1)
        return f"{signed(100 * row[value], 1)} points ({low} to {high})"
    return f"{signed(row[value])} ({signed(row['ci_low'])} to {signed(row['ci_high'])})"


def p_value(p):
    """Format a p-value; the smallest ones are not printed as zero."""
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def with_p(row):
    """Format an effect with its interval and p-value in one pair of brackets."""
    p = row["p_value"]
    relation = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
    low, high = signed(row["ci_low"]), signed(row["ci_high"])
    return f"{signed(row['estimate'])} ({low} to {high}; {relation})"


def markdown(headers, rows):
    """A markdown table from a list of rows."""
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def read_tables():
    """The result tables, indexed for lookups."""
    agreement = pd.read_csv(RESULTS / "agreement.csv")
    exact = agreement[agreement["metric"] == "exact"].set_index(["judge", "comparison"])
    equal = pd.read_csv(RESULTS / "equal_score.csv")
    equal = equal.set_index(["judge", "answers_by", "quantity"]).sort_index()
    decisions = pd.read_csv(RESULTS / "decisions.csv")
    decisions = decisions.set_index(["judge", "answers_by", "quantity"]).sort_index()
    swaps = pd.read_csv(RESULTS / "swap.csv")
    summary = pd.read_csv(RESULTS / "summary.csv").set_index("quantity")["count"]
    consistency = pd.read_csv(RESULTS / "consistency.csv").set_index("judge")
    return exact, equal, decisions, swaps, summary, consistency


def agreement_section(exact):
    """Section 1: agreement with people."""
    rows = []
    for judge in (PUBLISHED, MODEL):
        part = exact.loc[judge]
        rows.append(
            [
                SHORT[judge],
                interval(part.loc["judge vs human"], percent=True),
                interval(part.loc["judge vs human, double-rated rows"], percent=True),
                interval(part.loc["human vs human2"], percent=True),
                interval(part.loc["difference"], points=True),
            ]
        )
    headers = [
        "Judge",
        "Agrees with a person, all votes",
        "Same, items with two or more voters",
        "Two people agree",
        "Judge minus people",
    ]
    return markdown(headers, rows)


def equal_section(equal):
    """Section 2: leaning toward one model's answers at equal human verdicts."""
    rows = []
    for judge in (PUBLISHED, MODEL):
        for model, name in mtbench.NAMES.items():
            part = equal.loc[(judge, model)]
            rows.append(
                [
                    SHORT[judge],
                    name,
                    interval(part.loc["equal-score gap, double-rated rows"]),
                    interval(part.loc["second human at equal score"]),
                    interval(part.loc["judge minus second human"]),
                ]
            )
    headers = [
        "Judge",
        "Answers by",
        "Judge's lean",
        "A second person's lean",
        "Judge minus person",
    ]
    between = equal.loc[BETWEEN]
    lines = [
        f"- {name}: {interval(between.loc[(model, 'equal-score gap')])}"
        for model, name in mtbench.NAMES.items()
    ]
    return markdown(headers, rows), "\n".join(lines)


def swap_section(swaps):
    """Section 3: what moves the verdict of the judge run here."""
    rows = []
    for swap, part in swaps.groupby("swap", sort=False):
        effect = part[part["quantity"].str.startswith("effect")].iloc[0]
        changed = part[part["quantity"] == "share of items whose score changed"].iloc[0]
        rows.append(
            [
                swap,
                int(effect["n"]),
                interval(effect),
                p_value(effect["p_value"]),
                interval(changed, percent=True),
            ]
        )
    headers = ["What changes", "Items", "Effect on the verdict", "p", "Verdicts that changed"]
    return markdown(headers, rows)


def decision_section(decisions):
    """Section 4: an answer a person picked that the scorer does not pick."""
    rows = []
    for judge in (PUBLISHED, MODEL):
        for model, name in mtbench.NAMES.items():
            part = decisions.loc[(judge, model)]
            scorer = part.loc["judge fails a human pass, double-rated rows"]
            person = part.loc["second human fails a human pass"]
            rows.append(
                [
                    SHORT[judge],
                    name,
                    f"{scorer['focal']:.0%} vs {scorer['reference']:.0%}",
                    f"{person['focal']:.0%} vs {person['reference']:.0%}",
                    interval(
                        part.loc["judge fails a human pass: judge minus second human"], "difference"
                    ),
                ]
            )
    headers = [
        "Judge",
        "Answers by",
        "Judge does not pick it (this model vs others)",
        "A second person does not pick it",
        "Gap, judge minus person",
    ]
    return markdown(headers, rows)


def brief(exact, equal, swaps, summary):
    """The main numbers in three sentences, filled in from the tables."""
    effects = swaps[swaps["quantity"].str.startswith("effect")].set_index("swap")
    changed = swaps[swaps["quantity"] == "share of items whose score changed"].set_index("swap")
    order, names = "which answer is shown first", "which model's name the weaker answer carries"
    again = "nothing (the same prompt twice)"
    double = "judge vs human, double-rated rows"
    gap = "equal-score gap, double-rated rows"
    between = equal.loc[(BETWEEN, "gpt-4", "equal-score gap")]
    lines = [
        f"- On the {summary['items with two or more voters']:,} items with votes from two or "
        f"more people, GPT-4's published verdicts matched a human vote "
        f"{exact.loc[(PUBLISHED, double), 'estimate']:.1%} of the time and Claude Haiku 5.5's "
        f"{exact.loc[(MODEL, double), 'estimate']:.1%}. Two people matched each other "
        f"{exact.loc[(MODEL, 'human vs human2'), 'estimate']:.1%} of the time.",
        f"- At equal human verdicts, the GPT-4 judge's lean toward GPT-4's own answers was "
        f"{interval(equal.loc[(PUBLISHED, 'gpt-4', gap)])}. A second person in its place leaned "
        f"{interval(equal.loc[(PUBLISHED, 'gpt-4', 'second human at equal score')])}, which "
        f"leaves {interval(equal.loc[(PUBLISHED, 'gpt-4', 'judge minus second human')])}. "
        f"Claude Haiku 5.5, a judge from another developer, leaned "
        f"{interval(equal.loc[(MODEL, 'gpt-4', gap)])} toward the same answers. The difference "
        f"between the two judges, {interval(between)}, leaves room for an extra lean of the "
        f"GPT-4 judge toward its own answers, beyond Claude Haiku 5.5's, of up to about "
        f"{between['ci_high']:.2f} if the two judges track quality about equally closely. A "
        f"preference both judges share would not show in it.",
        f"- For Claude Haiku 5.5, the estimated effect of showing an answer first was "
        f"{with_p(effects.loc[order])}, and that of giving the weaker answer the other model's "
        f"name was {with_p(effects.loc[names])}. Running the same prompt twice changed "
        f"{changed.loc[again, 'estimate']:.1%} of verdicts.",
    ]
    return "\n".join(lines)


def main():
    """Write RESULTS.md."""
    exact, equal, decisions, swaps, summary, consistency = read_tables()
    n_items = int(consistency.loc[MODEL, "items"])
    total = len(mtbench.load_items())
    coverage = (
        f"All {total:,} items with a human vote were judged."
        if n_items == total
        else f"Interim: {n_items:,} of the {total:,} items with a human vote have been judged so"
        " far, drawn in random order."
    )
    coverage += (
        f" Claude Haiku 5.5 was called {summary['calls']:,} times. Replies without a readable"
        f" verdict, which are left out: {summary['replies without a verdict']}."
    )
    equal_table, between = equal_section(equal)
    no_ties = "judge vs human, ties left out"
    between_gpt4 = equal.loc[(BETWEEN, "gpt-4", "equal-score gap")]
    excess = "judge minus second human"
    template = (mtbench.HERE / "results_template.md").read_text()
    page = template.format(
        coverage=coverage,
        brief=brief(exact, equal, swaps, summary),
        rules_differ=summary["replies on which the two reading rules differ"],
        calls=f"{summary['calls']:,}",
        agreement=agreement_section(exact),
        gpt4_no_ties=f"{exact.loc[(PUBLISHED, no_ties), 'estimate']:.1%}",
        model_no_ties=f"{exact.loc[(MODEL, no_ties), 'estimate']:.1%}",
        humans_no_ties=f"{exact.loc[(MODEL, 'human vs human2, ties left out'), 'estimate']:.1%}",
        multi=f"{summary['items with two or more voters']:,}",
        items=f"{summary['items']:,}",
        equal=equal_table,
        between=between,
        between_gpt4=interval(between_gpt4),
        between_high=f"{between_gpt4['ci_high']:.2f}",
        excess_published=interval(equal.loc[(PUBLISHED, "gpt-4", excess)]),
        excess_model=interval(equal.loc[(MODEL, "gpt-4", excess)]),
        swaps=swap_section(swaps),
        decisions=decision_section(decisions),
        inconsistent_published=f"{consistency.loc[PUBLISHED, 'inconsistent']:.1%}",
        inconsistent_model=f"{consistency.loc[MODEL, 'inconsistent']:.1%}",
    )
    (mtbench.HERE / "RESULTS.md").write_text(page)
    print("wrote RESULTS.md")


if __name__ == "__main__":
    main()
