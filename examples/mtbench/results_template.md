# Two judges on MT-Bench

This page is built by `report.py` from the tables in `results/`. The numbers
are filled in from those tables; the text around them is fixed.

{coverage}

In brief:

{brief}

The data are the human votes from MT-Bench (Zheng et al., 2023): for 80
questions, people compared the answers of two models and picked the better one
or called a tie. Two judges are examined on the same items: the GPT-4 verdicts
published with the dataset, and Claude Haiku 5.5, run here with the original
judge prompts and the model's default settings. As in the dataset, a judge sees
each pair in both orders, and a pair on which its two calls disagree counts as
a tie. Claude Haiku 5.5's verdicts are read from the last [[A]], [[B]] or [[C]]
in each reply; the original study's parser checked for [[A]] first, then [[B]],
then [[C]]. The two rules differ on {rules_differ} of its {calls} replies.

Verdicts are coded +1, 0 and -1 from the side of one answer. Intervals are 95%
percentile intervals from a bootstrap that resamples the 80 questions.
Differences are computed before rounding.

## 1. Agreement with people

{agreement}

A judge is compared with single human votes, so the fair yardstick is how often
two people agree with each other on the same items. The last column is the
judge's agreement on the items with two or more voters minus that yardstick.

A tie counts as a verdict here. On the items with votes from two or more
people, with every tied vote and verdict left out, the published GPT-4 verdicts
match a human vote {gpt4_no_ties} of the time, Claude Haiku 5.5's
{model_no_ties}, and two people match each other {humans_no_ties}. Those are
the figures to set beside the agreement of over 80% given on the dataset card.

## 2. Does a judge lean toward one model's answers?

Among matchups in which a person gave the same verdict, does the judge side
more with one model's answers than with others? The lean is the judge's mean
verdict for that model's answers minus its mean verdict in matchups without
that model, at equal human verdicts. A second person's lean is the same
calculation with another human voter in the judge's place. This section and
section 4 use the {multi} of the {items} items that have votes from two or more
people, for every column including the judge's.

{equal}

A second person shows a lean too, toward the stronger models and away from the
weaker ones. One vote is a noisy reading of which answer is better, and a
strong model's answer that received a given vote is on average better than a
weak model's answer that received the same vote. A scorer that only tracks
quality will therefore seem to lean toward strong models at equal votes. The
last column takes that part out, with one caveat: a judge that tracks quality
more closely than a single person does will still show more of it.

The two judges can also be set against each other on the same items. GPT-4's
lean minus Claude Haiku 5.5's, at equal human verdicts:

{between}

For GPT-4's answers this difference is {between_gpt4}. If the two judges
track quality about equally closely, an extra lean of the GPT-4 judge toward
its own answers, beyond Claude Haiku 5.5's, of more than about {between_high}
is unlikely, and a smaller one cannot be ruled out. Two things limit this
comparison. Both judges lean toward GPT-4's answers more than a second person
does, as the last column above shows: by {excess_published} for the GPT-4
judge and by {excess_model} for Claude Haiku 5.5. A preference the two judges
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

{swaps}

The second row is the yardstick for the other two: with nothing changed,
that share of verdicts still comes out differently.

The published GPT-4 verdicts do not include the separate calls, only whether
the two orders disagreed. They did on {inconsistent_published} of these items.
For Claude Haiku 5.5 the figure is {inconsistent_model}. The two figures are
not directly comparable: the GPT-4 verdicts were made at temperature 0 in the
original study, while Claude Haiku 5.5 was run at its default settings, so its
figure includes the run-to-run variation shown in the second row.

## 4. Decisions

When a person picks an answer as the better one, how often does the judge not
pick it? The table compares each model's answers with the other matchups, and
puts a second person in the judge's place for comparison. It uses the same
items as section 2.

{decisions}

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
