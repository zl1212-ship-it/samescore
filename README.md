# samescore

**Same quality, same score?** AI models now grade essays, pick the better of
two answers and rate text in place of people. samescore checks whether such an
AI judge treats equal work equally: whether it agrees with people as often as
two people agree with each other, and whether it scores one group's work lower
than another's when the work is just as good.

**One finding from public data.** GPT-4, used as a judge of chatbot answers,
leaned toward GPT-4's own answers: among pairs that people judged the same
way, its verdicts favored those answers by +0.43. A second person, put in the
judge's seat, favored the same answers by +0.20. So about half of what looked
like the judge favoring its own answers also shows up when a second person
scores the same pairs; the judge's own extra lean is +0.23. The numbers and
how they were computed are in the
[worked example](https://github.com/zl1212-ship-it/samescore/blob/main/examples/mtbench/RESULTS.md),
and the story in plain words is in
[this blog post](https://zl1212-ship-it.github.io/education-methods/posts/ai-judge-second-person/).

It is for anyone who uses an AI to score work and wants to check it first:
teachers and test makers trying an AI grader, and researchers comparing
judges.

## What it checks

Four questions, one function each:

- **Does it agree with people?** `agreement` compares the judge with human
  scores, and with how often two people agree.
- **Same work, same score, across groups?** `equal_score` measures the gap
  between two groups at equal human scores, and how much of that gap noise in
  the human scores could explain.
- **Does a detail that should not matter move the score?** `swap_test` scores
  the same item in two versions that differ in one thing only, such as a name
  or the order of two answers.
- **Who passes and who fails?** `decisions` looks at a pass mark: how often the
  judge fails work a person passed, or passes work a person failed, in each of
  two groups.

Every estimate comes with an interval. The sections below run each check on
simulated data, show the output and explain how to read it.

## Install

```
pip install samescore
```

Python 3.11 or later. The package depends on numpy and pandas only.

## Agreement with human raters

The scores below are simulated, only to show the call and the output.

```python
import numpy as np
import pandas as pd

import samescore as ss

rng = np.random.default_rng(1)
quality = rng.normal(3.5, 1.0, 500)


def rate(noise):
    return np.clip(np.rint(quality + rng.normal(0, noise, 500)), 1, 6)


scores = pd.DataFrame({"human": rate(0.5), "human2": rate(0.5), "judge": rate(0.8)})
table = ss.agreement(
    scores, human="human", judge="judge", human2="human2", metrics=["exact", "qwk"]
)
print(table.round(3).to_string(index=False))
```

```
                       comparison metric  estimate  ci_low  ci_high   n
                   judge vs human  exact     0.406   0.364    0.450 500
                   judge vs human    qwk     0.639   0.585    0.690 500
judge vs human, double-rated rows  exact     0.406   0.364    0.450 500
judge vs human, double-rated rows    qwk     0.639   0.585    0.690 500
                  human vs human2  exact     0.480   0.436    0.524 500
                  human vs human2    qwk     0.723   0.677    0.763 500
                       difference  exact    -0.074  -0.132   -0.012 500
                       difference    qwk    -0.084  -0.129   -0.037 500
```

Reading the table:

- `judge vs human` uses every row that has both scores.
- `human vs human2` is the benchmark: how well two human raters agree on the
  rows that have a second rating. `judge vs human, double-rated rows` is the
  judge on those same rows.
- `difference` is the judge's agreement minus the benchmark. Here the simulated
  judge was given more rating noise than the human raters, and the difference
  in quadratic weighted kappa (`qwk`) is below zero with an interval that
  excludes zero.

For the benchmark to be a fair one, `human` and `human2` should each be one
rater's score. An average of several raters is more reliable than any single
rater, and a judge compared against it will look better than a person would.

Other statistics are available through `metrics`: `adjacent`, `kappa`,
`pearson`, `mean_diff`, `rmse` and `smd`. The functions behind them are in
`samescore.metrics`. `by` takes a column of group labels and returns the same
table for each group.

## Gaps between groups at equal human scores

Two essays that human raters scored the same should get the same score from a
judge, whichever group their writers belong to. `equal_score` measures the gap.

In the simulated data below, group B's essays are weaker on average, the human
scores carry rating error, and the judge marks group B down by 0.2 points.

```python
import numpy as np
import pandas as pd

import samescore as ss

rng = np.random.default_rng(2)
n = 4000
in_b = rng.random(n) < 0.3
quality = rng.normal(3.5, 1.0, n) - 0.8 * in_b


def human_score():
    return np.clip(np.rint(quality + rng.normal(0, 0.6, n)), 1, 6)


essays = pd.DataFrame(
    {
        "group": np.where(in_b, "B", "A"),
        "human": human_score(),
        "human2": human_score(),
        "judge": quality - 0.2 * in_b + rng.normal(0, 0.5, n),
    }
)
table = ss.equal_score(
    essays, human="human", judge="judge", group="group", focal="B", reference="A", human2="human2"
)
print(table.round(3).to_string(index=False))
```

```
                          quantity  estimate  ci_low  ci_high  n_focal  n_reference  matched
                           raw gap    -0.213  -0.267   -0.159     1223         2777      NaN
                   equal-score gap    -0.449  -0.500   -0.395     1223         2777      1.0
           gap at reliability 1.00    -0.446  -0.496   -0.394     1223         2777      NaN
           gap at reliability 0.90    -0.382  -0.433   -0.329     1223         2777      NaN
           gap at reliability 0.80    -0.299  -0.354   -0.244     1223         2777      NaN
           gap at reliability 0.70    -0.190  -0.251   -0.128     1223         2777      NaN
equal-score gap, double-rated rows    -0.449  -0.500   -0.395     1223         2777      1.0
       second human at equal score    -0.260  -0.320   -0.195     1223         2777      1.0
          judge minus second human    -0.190  -0.249   -0.129     1223         2777      NaN
             estimated reliability     0.700   0.684    0.716     1223         2777      NaN
      gap at estimated reliability    -0.191  -0.251   -0.130     1223         2777      NaN
 reliability where the gap is zero     0.579     NaN      NaN     1223         2777      NaN
```

Reading the table:

- `equal-score gap` is -0.449, more than twice the 0.2 that was built in. The
  rest comes from rating error in the human score. At a given human score, an
  essay's expected quality is pulled toward its group's average, so among
  essays with the same human score, group B's are weaker on average. A judge
  with no bias at all would show that part of the gap too.
- `second human at equal score` shows that part directly. A second human rater
  put in the judge's seat gives group B's essays 0.26 less at equal first-rater
  scores, and no machine is involved.
- `judge minus second human` and `gap at estimated reliability` both land near
  the 0.2 that was built in. The first subtracts what the second human shows.
  The second compares essays at equal expected quality. It estimates the
  rating error from how far the two human scores differ (half the variance of
  their difference), and `estimated reliability` is the reliability of one
  human score that this implies.
- Without a second rating, the `gap at reliability` rows show the gap under
  assumed reliabilities, and the last row gives the reliability at which it
  would be zero. A reliability here refers to the human score over all the rows
  used, pooled over groups and strata.

`strata` keeps comparisons within a prompt, a task or a question, so that a
group's mix of prompts does not leak into the gap.

These corrections rest on assumptions: rating error that is unrelated to
quality and to group and equally large in both groups, and a judge whose scores
rise linearly with quality. The estimated reliability also assumes that the
two human scores have the same error variance and that second ratings were not
given because of the first score: second reads of borderline essays only, or
adjudication reads, cannot calibrate it. `judge minus second human` takes the
second human as the yardstick, so a judge whose scores move more with quality
than a human rater's do will show a larger gap for that reason alone. The rows
are ways to gauge how much of a gap rating error could explain. They do not
show what caused the rest.

## Swap tests

Score the same item in two versions that differ in one detail that should not
matter: the name on an essay, the order in which two answers are shown, who is
said to have written an answer. Nothing else differs, so a consistent difference
in scores is the effect of that detail on the judge.

In the simulated data below every essay is scored twice, once under each of two
names, and the judge takes off 0.15 points before rounding when the essay
carries the second name.

```python
import numpy as np
import pandas as pd

import samescore as ss

rng = np.random.default_rng(3)
n = 300
quality = rng.normal(3.5, 1.0, n)
scorings = pd.concat(
    [
        pd.DataFrame(
            {
                "essay": np.arange(n),
                "name": name,
                "score": np.clip(np.rint(quality + shift + rng.normal(0, 0.4, n)), 1, 6),
            }
        )
        for name, shift in (("name A", 0.0), ("name B", -0.15))
    ]
)
table = ss.swap_test(scorings, score="score", version="name", item="essay")
print(table.round(4).to_string(index=False))
```

```
                          quantity  estimate  ci_low  ci_high  p_value   n
                mean score, name A    3.5900  3.4600   3.7167      NaN 300
                mean score, name B    3.3700  3.2433   3.4933      NaN 300
      effect (name B minus name A)   -0.2200 -0.2967  -0.1400   0.0002 300
share of items whose score changed    0.4433  0.3933   0.5000      NaN 300
     share scored higher as name B    0.1200  0.0866   0.1567      NaN 300
      share scored lower as name B    0.3233  0.2700   0.3733      NaN 300
```

Reading the table:

- `effect` is the mean change in score when only the name changes. Its interval
  comes from resampling essays.
- `p_value` comes from exchanging labels. If the name made no difference to
  any essay, the two scorings of each essay would be interchangeable, so the
  observed effect is compared with the effects after swapping the two labels
  on randomly chosen essays, 5,000 times. 0.0002 is the smallest value 5,000
  exchanges can give. This holds when both versions of an essay are scored
  under the same settings, in random or interleaved order.
- The three shares say how many essays moved at all and in which direction.

When scoring every item twice costs too much, score each item in one version
chosen at random. `assign(items, versions=("name A", "name B"), block="prompt")`
draws the versions in equal numbers within each prompt, and `swap_test` then
takes `block="prompt"` in place of `item`. Its p-value then rests on that
random assignment.

## Decisions at a cutoff

Scores often feed a decision: pass or fail, admit or reject. `decisions`
compares two groups on how often the judge's decision departs from the human
one. The example uses the same simulated essays as the section on gaps between
groups, with 4 as the pass mark. The judge gives fractional scores, so it
passes an essay from 3.5 up, as it would after rounding.

```python
import numpy as np
import pandas as pd

import samescore as ss

rng = np.random.default_rng(2)
n = 4000
in_b = rng.random(n) < 0.3
quality = rng.normal(3.5, 1.0, n) - 0.8 * in_b


def human_score():
    return np.clip(np.rint(quality + rng.normal(0, 0.6, n)), 1, 6)


essays = pd.DataFrame(
    {
        "group": np.where(in_b, "B", "A"),
        "human": human_score(),
        "human2": human_score(),
        "judge": quality - 0.2 * in_b + rng.normal(0, 0.5, n),
    }
)
table = ss.decisions(
    essays,
    human="human",
    judge="judge",
    group="group",
    focal="B",
    reference="A",
    cutoff=4,
    judge_cutoff=3.5,
    human2="human2",
)
pd.set_option("display.width", 200)
print(table.round(3).to_string(index=False))
```

```
                                               quantity  focal  reference  difference  ci_low  ci_high  n_focal  n_reference
                                    passed by the human  0.255      0.519      -0.263  -0.294   -0.233     1223         2777
                                    passed by the judge  0.193      0.524      -0.331  -0.358   -0.301     1223         2777
                               judge fails a human pass  0.442      0.217       0.225   0.166    0.284      312         1440
 judge fails a human pass: from the mix of human scores    NaN        NaN       0.041   0.028    0.054      312         1440
        judge fails a human pass: at equal human scores    NaN        NaN       0.184   0.125    0.239      312         1440
    judge fails a human pass: focal items with no match    NaN        NaN       0.000   0.000    0.000      312         1440
            judge fails a human pass, double-rated rows  0.442      0.217       0.225   0.166    0.284      312         1440
                        second human fails a human pass  0.340      0.236       0.104   0.045    0.166      312         1440
     judge fails a human pass: judge minus second human    NaN        NaN       0.121   0.057    0.187      312         1440
                              judge passes a human fail  0.068      0.245      -0.177  -0.205   -0.149      911         1337
judge passes a human fail: from the mix of human scores    NaN        NaN      -0.046  -0.060   -0.034      911         1337
       judge passes a human fail: at equal human scores    NaN        NaN      -0.130  -0.156   -0.105      911         1337
   judge passes a human fail: focal items with no match    NaN        NaN       0.000   0.000    0.000      911         1337
           judge passes a human fail, double-rated rows  0.068      0.245      -0.177  -0.205   -0.149      911         1337
                       second human passes a human fail  0.135      0.275      -0.140  -0.173   -0.109      911         1337
    judge passes a human fail: judge minus second human    NaN        NaN      -0.036  -0.070   -0.003      911         1337
```

Reading the table:

- The judge fails 44% of group B's essays that the human passed, against 22%
  of group A's: a gap of 0.225.
- 0.041 of that gap comes from the mix of human scores. Group B's passing
  essays sit closer to the pass mark, and a second scorer tends to fail those
  more often. The other 0.184 is the gap among essays with the same human
  score. A third part, here zero, would come from group B essays for which no
  group A essay has the same human score (and the same stratum, with
  `strata`).
- A second human rater also fails more of group B's passes than of group A's,
  by 0.104. Part of that is the mix of human scores again, and part is the
  rating error described in the section on gaps between groups. The judge's
  gap is 0.121 larger than the second human's.
- The lower half of the table does the same for essays the human failed.

The caveats from the section on gaps between groups apply here too.

## Several human ratings per item

When items were rated by a varying number of people, the data comes as one row
per rating. `pair_ratings` turns it into pairs of ratings by different raters
on the same item, with weights that make every rating of an item with two or
more raters count once. The result goes into the functions above with
`weight="weight"` and the item, or something larger, as `cluster`. Items rated
by only one person are left out of the pairs, so compute the judge's agreement
with every rating on the original table as well.

## How the intervals are computed

Percentile intervals from a cluster bootstrap with 2,000 resamples by default.
Whole clusters are drawn with replacement. `cluster` names the unit to resample
together, such as the question or the writer; without it every row is its own
cluster. Scores that share a question or a writer are not independent, and
resampling them row by row makes intervals too narrow. Rows that compare two
quantities use the same resamples for both, so they are paired comparisons.
The functions warn when there are fewer than 20 clusters overall, in either of
the two groups compared, in a group given with `by`, or among the double-rated
rows, overall or in either group, since the intervals are then likely too
narrow. They also warn when some
resamples cannot be computed, for example because a small group drew no
clusters. The seed is fixed by default, so the same call returns the same
table. `weight` takes a column of row weights. Rows missing a score, a group, a
stratum, or a cluster or weight value are left out; a row without a second
human score is left out of the double-rated comparisons only.

## Related tools

Between them, several packages test LLM judges for effects of position and
verbosity, for self-preference and for stability over repeated calls:
[judgecal](https://pypi.org/project/judgecal/),
[judgekit](https://pypi.org/project/judgekit/),
[juryrig](https://pypi.org/project/juryrig/),
[judicator](https://pypi.org/project/judicator/) and
[judge-bench](https://pypi.org/project/judge-bench/). For those questions they
are the place to start. RAND's
[judge-reliability-harness](https://github.com/RANDCorporation/judge-reliability-harness)
generates validation data for LLM judges.
[AltTest](https://github.com/nitaytech/AltTest) implements a test of whether an
LLM can stand in for human annotators (Calderon, Reichart and Dror, 2025).
[aiDIF](https://cran.r-project.org/package=aiDIF), an R package, looks for
differential item functioning in tests scored by AI.
[Fairlearn](https://fairlearn.org) reports error rates by group for
classifiers in general.

samescore covers a narrower ground: comparing two groups at equal human scores
and at a cutoff while allowing for rating error in the human scores, and a
general swap test. The descriptions above follow each project's own
documentation as of December 2026.

## How it was made

I decided what samescore checks and how it reports results, and I am
responsible for it. The code, tests and documentation were written by an AI
coding assistant, under my direction. The tests and the worked example are
public, so anyone can check the results.

## Citing

If you use samescore, GitHub's "Cite this repository" button gives a
reference built from `CITATION.cff`. Each release from 0.1.1 on is also
archived on Zenodo, under the DOI
[10.5281/zenodo.25086908](https://doi.org/10.5281/zenodo.25086908) for all
versions.

## License

MIT. The files in `examples/mtbench/results/` are derived from the MT-Bench
human judgments and are shared under CC-BY-4.0; see
[examples/mtbench/README.md](https://github.com/zl1212-ship-it/samescore/blob/main/examples/mtbench/README.md).
