# MT-Bench: two judges against human votes

This example runs the four checks of samescore on public data. The items are
pairs of model answers to the 80 questions of MT-Bench, each with one or more
human votes for the better answer. Two judges are checked on them: the GPT-4
verdicts published with the dataset, and Claude Haiku 5.5, which was run for
this example with the original judge prompts.

The results are in [RESULTS.md](RESULTS.md).

## Data and credits

- Human votes and the published GPT-4 verdicts: the dataset
  [lmsys/mt_bench_human_judgments](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments),
  licensed CC-BY-4.0. Zheng et al. (2023), "Judging LLM-as-a-Judge with
  MT-Bench and Chatbot Arena", arXiv:2306.05685.
- Judge prompts, question categories and reference answers: the
  [FastChat](https://github.com/lm-sys/FastChat) repository, licensed
  Apache-2.0, at commit `587d5cf`.

None of these files is stored here. `mtbench.py` downloads them into `raw/` and
checks each one against a SHA-256 sum. The files in `results/` are derived from
the dataset and are shared under the same CC-BY-4.0 terms.

## What was run

Claude Haiku 5.5 (`claude-haiku-5-5`) was called through the Anthropic API on
10 December 2026 with its default settings: 7,556 calls, which cost 3.62 US
dollars at the list price that day (0.10 and 0.50 dollars per million input and
output tokens).

- Every one of the 1,814 items was judged in both orders.
- Every item was judged twice more in one order drawn at random, with a line
  naming the model behind each answer: once truthfully, once with the two
  names exchanged.
- For 300 items drawn at random, one of the order calls was made a second time.

`results/judgments-claude-haiku-5-5.jsonl.gz` has the full replies, and
`results/calls-claude-haiku-5-5.csv` the verdict read from each one.
`analyze.py` reads every verdict again from the reply text, from the last
[[A]], [[B]] or [[C]] in it. The original study's parser checked for [[A]]
first, then [[B]], then [[C]]; the two rules differ on one of the 7,556
replies. The `winner` field in the replies file was recorded during the run
with the original study's rule and is not used.

## Run it again

From the root of the repository:

```
pip install -e ".[example]"
cd examples/mtbench
python analyze.py
python report.py
```

The `example` extra adds the Anthropic SDK and pyarrow, and asks for numpy 2
or later, which current pyarrow needs.

`analyze.py` rebuilds the tables in `results/` from the stored verdicts and
makes no model calls. It takes a little over a minute on a laptop. `report.py`
rebuilds `RESULTS.md` from the tables.

To collect verdicts yourself, remove the two files named above and run
`run_judge.py`, first on a few items:

```
python run_judge.py --items 50 --max-usd 0.50
python run_judge.py --max-usd 6
```

It reads the API key from `ANTHROPIC_API_KEY`, skips calls that are already on
file, adds up the cost from the token counts the API returns, and stops before
the total passes `--max-usd`. To try another provider, replace the function
`ask` and the prices at the top of the script.

## Files

| File | What it does |
|---|---|
| `mtbench.py` | downloads the data, builds the items and the judge prompts, reads verdicts |
| `run_judge.py` | has a judge model give verdicts, within a budget |
| `analyze.py` | runs the four checks on both judges and writes the tables |
| `report.py`, `results_template.md` | turn the tables into `RESULTS.md` |
