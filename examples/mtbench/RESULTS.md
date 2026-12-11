# Two judges on MT-Bench

This page is built by `report.py` from the tables in `results/`. The numbers
are filled in from those tables; the text around them is fixed.

All 1,814 items with a human vote were judged. Claude Haiku 5.5 was called 7,556 times. Replies without a readable verdict, which are left out: 1.

In brief:

- On the 960 items with votes from two or more people, GPT-4's published verdicts matched a human vote 66.0% of the time and Claude Haiku 5.5's 67.5%. Two people matched each other 66.5% of the time.
- At equal human verdicts, the GPT-4 judge's lean toward GPT-4's own answers was +0.43 (+0.35 to +0.51). A second person in its place leaned +0.20 (+0.16 to +0.25), which leaves +0.23 (+0.14 to +0.31). Claude Haiku 5.5, a judge from another developer, leaned +0.37 (+0.28 to +0.44) toward the same answers. The difference between the two judges, +0.06 (-0.04 to +0.17), leaves room for an extra lean of the GPT-4 judge toward its own answers, beyond Claude Haiku 5.5's, of up to about 0.17 if the two judges track quality about equally closely. A preference both judges share would not show in it.
- For Claude Haiku 5.5, the estimated effect of showing an answer first was +0.02 (0.00 to +0.05; p = 0.056), and that of giving the weaker answer the other model's name was +0.04 (+0.02 to +0.06; p < 0.001). Running the same prompt twice changed 7.7% of verdicts.

The data are the human votes from MT-Bench (Zheng et al., 2023): for 80
questions, people compared the answers of two models and picked the better one
or called a tie. Two judges are examined on the same items: the GPT-4 verdicts
published with the dataset, and Claude Haiku 5.5, run here with the original
judge prompts and the model's default settings. As in the dataset, a judge sees
each pair in both orders, and a pair on which its two calls disagree counts as
a tie. Claude Haiku 5.5's verdicts are read from the last [[A]], [[B]] or [[C]]
in each reply; the original study's parser checked for [[A]] first, then [[B]],
then [[C]]. The two rules differ on 1 of its 7,556 replies.

Verdicts are coded +1, 0 and -1 from the side of one answer. Intervals are 95%
percentile intervals from a bootstrap that resamples the 80 questions.
Differences are computed before rounding.

## 1. Agreement with people

| Judge | Agrees with a person, all votes | Same, items with two or more voters | Two people agree | Judge minus people |
|---|---|---|---|---|
| GPT-4 (published verdicts) | 66.2% (63.2% to 69.1%) | 66.0% (62.4% to 69.2%) | 66.5% (63.5% to 69.6%) | -0.6 points (-3.9 to +2.6) |
| Claude Haiku 5.5 (run here) | 67.4% (64.7% to 70.1%) | 67.5% (64.3% to 70.7%) | 66.5% (63.5% to 69.6%) | +1.0 points (-1.6 to +3.4) |

A judge is compared with single human votes, so the fair yardstick is how often
two people agree with each other on the same items. The last column is the
judge's agreement on the items with two or more voters minus that yardstick.

A tie counts as a verdict here. On the items with votes from two or more
people, with every tied vote and verdict left out, the published GPT-4 verdicts
match a human vote 85.5% of the time, Claude Haiku 5.5's
85.1%, and two people match each other 83.8%. Those are
the figures to set beside the agreement of over 80% given on the dataset card.

## 2. Does a judge lean toward one model's answers?

Among matchups in which a person gave the same verdict, does the judge side
more with one model's answers than with others? The lean is the judge's mean
verdict for that model's answers minus its mean verdict in matchups without
that model, at equal human verdicts. A second person's lean is the same
calculation with another human voter in the judge's place. This section and
section 4 use the 960 of the 1,814 items that have votes from two or more
people, for every column including the judge's.

| Judge | Answers by | Judge's lean | A second person's lean | Judge minus person |
|---|---|---|---|---|
| GPT-4 (published verdicts) | GPT-4 | +0.43 (+0.35 to +0.51) | +0.20 (+0.16 to +0.25) | +0.23 (+0.14 to +0.31) |
| GPT-4 (published verdicts) | GPT-3.5 | +0.06 (-0.02 to +0.14) | +0.12 (+0.10 to +0.16) | -0.07 (-0.14 to +0.01) |
| GPT-4 (published verdicts) | Claude-v1 | +0.14 (+0.02 to +0.25) | +0.10 (+0.04 to +0.17) | +0.03 (-0.08 to +0.14) |
| GPT-4 (published verdicts) | Vicuna-13B | -0.01 (-0.10 to +0.08) | -0.01 (-0.04 to +0.02) | 0.00 (-0.08 to +0.09) |
| GPT-4 (published verdicts) | Alpaca-13B | -0.31 (-0.41 to -0.21) | -0.18 (-0.22 to -0.13) | -0.13 (-0.23 to -0.03) |
| GPT-4 (published verdicts) | LLaMA-13B | -0.43 (-0.51 to -0.34) | -0.38 (-0.45 to -0.32) | -0.04 (-0.11 to +0.04) |
| Claude Haiku 5.5 (run here) | GPT-4 | +0.37 (+0.28 to +0.44) | +0.20 (+0.16 to +0.25) | +0.16 (+0.07 to +0.25) |
| Claude Haiku 5.5 (run here) | GPT-3.5 | +0.11 (+0.03 to +0.19) | +0.12 (+0.10 to +0.16) | -0.01 (-0.09 to +0.06) |
| Claude Haiku 5.5 (run here) | Claude-v1 | +0.16 (+0.05 to +0.28) | +0.10 (+0.04 to +0.17) | +0.06 (-0.05 to +0.17) |
| Claude Haiku 5.5 (run here) | Vicuna-13B | -0.08 (-0.19 to +0.01) | -0.01 (-0.04 to +0.02) | -0.07 (-0.17 to +0.03) |
| Claude Haiku 5.5 (run here) | Alpaca-13B | -0.28 (-0.36 to -0.20) | -0.18 (-0.22 to -0.13) | -0.10 (-0.18 to -0.03) |
| Claude Haiku 5.5 (run here) | LLaMA-13B | -0.39 (-0.47 to -0.32) | -0.38 (-0.45 to -0.32) | -0.01 (-0.09 to +0.07) |

A second person shows a lean too, toward the stronger models and away from the
weaker ones. One vote is a noisy reading of which answer is better, and a
strong model's answer that received a given vote is on average better than a
weak model's answer that received the same vote. A scorer that only tracks
quality will therefore seem to lean toward strong models at equal votes. The
last column takes that part out, with one caveat: a judge that tracks quality
more closely than a single person does will still show more of it.

The two judges can also be set against each other on the same items. GPT-4's
lean minus Claude Haiku 5.5's, at equal human verdicts:

- GPT-4: +0.06 (-0.04 to +0.17)
- GPT-3.5: -0.05 (-0.15 to +0.04)
- Claude-v1: -0.03 (-0.12 to +0.06)
- Vicuna-13B: +0.07 (-0.02 to +0.17)
- Alpaca-13B: -0.03 (-0.13 to +0.08)
- LLaMA-13B: -0.03 (-0.11 to +0.05)

For GPT-4's answers this difference is +0.06 (-0.04 to +0.17). If the two judges
track quality about equally closely, an extra lean of the GPT-4 judge toward
its own answers, beyond Claude Haiku 5.5's, of more than about 0.17
is unlikely, and a smaller one cannot be ruled out. Two things limit this
comparison. Both judges lean toward GPT-4's answers more than a second person
does, as the last column above shows: by +0.23 (+0.14 to +0.31) for the GPT-4
judge and by +0.16 (+0.07 to +0.25) for Claude Haiku 5.5. A preference the two judges
share would not show in their difference. And a difference in how closely they
track quality would show in it: it could look like a preference for GPT-4's
answers, or hide one.

## 3. What moves the verdict?

For Claude Haiku 5.5, three kinds of second call were made on the same items:
the same pair in the other order, the same prompt once more, and the same pair
with a line naming the model behind each answer, either truthfully or with the
two names exchanged. In the last row the effect is the change in the verdict
for the answer of the model people preferred less often, when it carries the
other model's name.

| What changes | Items | Effect on the verdict | p | Verdicts that changed |
|---|---|---|---|---|
| which answer is shown first | 1814 | +0.02 (0.00 to +0.05) | 0.056 | 9.0% (7.4% to 10.7%) |
| nothing (the same prompt twice) | 300 | +0.02 (-0.03 to +0.06) | 0.602 | 7.7% (4.3% to 11.0%) |
| which model's name the weaker answer carries | 1813 | +0.04 (+0.02 to +0.06) | < 0.001 | 8.0% (6.5% to 9.5%) |

The second row is the yardstick for the other two: with nothing changed,
that share of verdicts still comes out differently.

The published GPT-4 verdicts do not include the separate calls, only whether
the two orders disagreed. They did on 16.0% of these items.
For Claude Haiku 5.5 the figure is 9.0%. The two figures are
not directly comparable: the GPT-4 verdicts were made at temperature 0 in the
original study, while Claude Haiku 5.5 was run at its default settings, so its
figure includes the run-to-run variation shown in the second row.

## 4. Decisions

When a person picks an answer as the better one, how often does the judge not
pick it? The table compares each model's answers with the other matchups, and
puts a second person in the judge's place for comparison. It uses the same
items as section 2.

| Judge | Answers by | Judge does not pick it (this model vs others) | A second person does not pick it | Gap, judge minus person |
|---|---|---|---|---|
| GPT-4 (published verdicts) | GPT-4 | 13% vs 31% | 22% vs 29% | -0.11 (-0.18 to -0.04) |
| GPT-4 (published verdicts) | GPT-3.5 | 29% vs 27% | 25% vs 26% | +0.04 (-0.04 to +0.12) |
| GPT-4 (published verdicts) | Claude-v1 | 27% vs 28% | 25% vs 28% | +0.02 (-0.07 to +0.11) |
| GPT-4 (published verdicts) | Vicuna-13B | 40% vs 25% | 36% vs 25% | +0.05 (-0.05 to +0.14) |
| GPT-4 (published verdicts) | Alpaca-13B | 55% vs 31% | 49% vs 28% | +0.03 (-0.09 to +0.13) |
| GPT-4 (published verdicts) | LLaMA-13B | 91% vs 36% | 79% vs 35% | +0.11 (-0.02 to +0.27) |
| Claude Haiku 5.5 (run here) | GPT-4 | 10% vs 21% | 22% vs 29% | -0.04 (-0.11 to +0.03) |
| Claude Haiku 5.5 (run here) | GPT-3.5 | 17% vs 21% | 25% vs 26% | -0.02 (-0.08 to +0.04) |
| Claude Haiku 5.5 (run here) | Claude-v1 | 16% vs 20% | 25% vs 28% | -0.01 (-0.07 to +0.07) |
| Claude Haiku 5.5 (run here) | Vicuna-13B | 34% vs 18% | 36% vs 25% | +0.06 (-0.04 to +0.16) |
| Claude Haiku 5.5 (run here) | Alpaca-13B | 44% vs 22% | 49% vs 28% | +0.01 (-0.09 to +0.12) |
| Claude Haiku 5.5 (run here) | LLaMA-13B | 81% vs 25% | 79% vs 35% | +0.12 (-0.04 to +0.30) |

## Limits

- The groups here are the models that wrote the answers, not groups of people.
  The dataset has no information about people whose work is judged.
- Six models from 2023 and 80 questions. Intervals are wide, and nothing here
  says how a judge behaves on other tasks.
- Most items have one or two human votes. Sections 2 and 4 use only the items
  with votes from at least two people.
- The published GPT-4 verdicts were made at temperature 0. Claude Haiku 5.5
  was run once per call at its default settings; section 3 shows how much its
  verdicts vary from run to run.
- The questions, answers, votes and GPT-4 verdicts have been public since 2023.
  A judge trained later may have seen them, which could raise its agreement
  with people or with GPT-4.
- Claude Haiku 5.5 comes from Anthropic, which also made Claude-v1, one of the
  six models. Its lean toward Claude-v1's answers is in section 2.
- The names test covers one explicit cue. It does not test whether a judge
  recognizes a model's writing without being told.
- Earlier work has reported position effects and self-preference in LLM
  judges, including the study this dataset comes from. This page applies a set
  of checks to public data; it does not claim a new finding.
