"""Have a judge model give verdicts on the MT-Bench pairs.

Every item goes through up to three kinds of call:

order    two calls with the original prompt, with either answer shown first
labels   two calls in one order drawn at random: once with a line naming the
         model behind each answer, once with the two names exchanged
repeat   for 300 items drawn at random, the first order call a second time,
         to see how much verdicts change when nothing changes

Calls already in the output file are skipped, so the script can be stopped and
started again. It adds up what the calls cost from the token counts the API
returns and stops before the total in the file passes ``--max-usd``.

    python run_judge.py --items 50 --max-usd 0.50      # a first try on 50 items
    python run_judge.py --max-usd 6                    # everything

The judge is called in ``ask``; to try another provider, replace that function
and the prices.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import anthropic
import mtbench
import numpy as np

import samescore as ss

# US dollars per million tokens (input, output), read from the provider's price list on 2026-12-10
PRICES = {"claude-haiku-5-5": (0.10, 0.50)}
N_REPEAT = 300


def plan_calls(items, n_items=None):
    """Return the calls to make, item by item, in a fixed random order of items."""
    first_shown = ss.assign(items, versions=("m1", "m2"), block="question", seed=1)
    repeated = set(np.random.default_rng(2).permutation(len(items))[:N_REPEAT])
    order = np.random.default_rng(0).permutation(len(items))
    calls = []
    for position in order[:n_items]:
        item = items.iloc[position]["item"]
        calls.append((item, "m1", "none", 0))
        calls.append((item, "m2", "none", 0))
        calls.append((item, first_shown.iloc[position], "true", 0))
        calls.append((item, first_shown.iloc[position], "swapped", 0))
        if position in repeated:
            calls.append((item, "m1", "none", 1))
    return calls


def ask(client, model, system, user, effort=None):
    """Send one judging prompt; return the reply text, token counts and stop reason."""
    options = {"output_config": {"effort": effort}} if effort else {}
    response = client.messages.create(
        model=model,
        max_tokens=4096,
        system=system,
        messages=[{"role": "user", "content": user}],
        **options,
    )
    text = "".join(block.text for block in response.content if block.type == "text")
    usage = response.usage
    return text, usage.input_tokens, usage.output_tokens, response.stop_reason


def main():
    """Run the calls that are not in the output file yet, within the budget and the time."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default="claude-haiku-5-5")
    parser.add_argument("--items", type=int, default=None, help="only the first N items")
    parser.add_argument("--max-usd", type=float, default=0.50, help="stop before this total")
    parser.add_argument("--minutes", type=float, default=None, help="stop after this long")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--effort", default=None, help="low, medium, high; default: the model's")
    args = parser.parse_args()
    price_in, price_out = PRICES[args.model]

    mtbench.fetch()
    items = mtbench.load_items()
    by_key = items.set_index("item")
    path = mtbench.HERE / "results" / f"judgments-{args.model}.jsonl"
    done, spent = set(), 0.0
    packed = path.with_name(path.name + ".gz")
    if not path.exists() and packed.exists():
        path.write_bytes(gzip.decompress(packed.read_bytes()))
    if path.exists():
        for line in path.read_text().splitlines():
            record = json.loads(line)
            done.add((record["item"], record["first"], record["labels"], record["replicate"]))
            spent += (record["input_tokens"] * price_in + record["output_tokens"] * price_out) / 1e6
    todo = [call for call in plan_calls(items, args.items) if call not in done]
    print(f"{len(done)} calls on file (${spent:.4f}); {len(todo)} to make; cap ${args.max_usd:.2f}")

    client = anthropic.Anthropic(max_retries=6)
    started = time.monotonic()

    def run(call):
        item, first, labels, replicate = call
        system, user = mtbench.build_prompt(by_key.loc[item], first, labels)
        text, tokens_in, tokens_out, stop = ask(client, args.model, system, user, args.effort)
        return {
            "item": item,
            "first": first,
            "labels": labels,
            "replicate": replicate,
            "winner": mtbench.parse_winner(text),
            "stop_reason": stop,
            "input_tokens": tokens_in,
            "output_tokens": tokens_out,
            "text": text,
        }

    made, failed, largest, stopped = 0, 0, 0.0, None
    waiting = iter(todo)
    with ThreadPoolExecutor(args.workers) as pool, path.open("a") as out:
        running = set()
        while True:
            out_of_time = (
                args.minutes is not None and time.monotonic() - started > args.minutes * 60
            )
            # leave room for the calls in flight, each assumed to cost as much as the dearest so far
            room = spent + (len(running) + 1) * max(largest, 0.002) <= args.max_usd
            while len(running) < args.workers and room and not out_of_time and not stopped:
                call = next(waiting, None)
                if call is None:
                    break
                running.add(pool.submit(run, call))
                room = spent + (len(running) + 1) * max(largest, 0.002) <= args.max_usd
            if not running:
                break
            finished, running = wait(running, return_when=FIRST_COMPLETED)
            for future in finished:
                try:
                    record = future.result()
                except (anthropic.RateLimitError, anthropic.APIConnectionError) as error:
                    failed += 1
                    print(f"call failed, left for the next run: {type(error).__name__}")
                    continue
                except anthropic.APIStatusError as error:
                    failed += 1
                    if error.status_code < 500:
                        # a rejected request (no credit, bad key, unknown model) will not get better
                        stopped = stopped or f"{type(error).__name__}: {error.message}"
                    continue
                out.write(json.dumps(record) + "\n")
                out.flush()
                cost = record["input_tokens"] * price_in + record["output_tokens"] * price_out
                spent, largest, made = spent + cost / 1e6, max(largest, cost / 1e6), made + 1
                if made % 100 == 0:
                    print(f"  {made} calls, ${spent:.4f} so far")

    left = len(todo) - made
    print(f"made {made} calls ({failed} failed); ${spent:.4f} in the file; {left} calls left")
    if stopped:
        print(f"stopped early: {stopped}")


if __name__ == "__main__":
    main()
