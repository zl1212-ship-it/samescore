"""Data and judge prompts for the MT-Bench example.

Human votes and the published GPT-4 verdicts come from the dataset
lmsys/mt_bench_human_judgments (CC-BY-4.0; Zheng et al., 2023, "Judging
LLM-as-a-Judge with MT-Bench and Chatbot Arena"). The judge prompts, question
categories and reference answers come from the FastChat repository
(Apache-2.0), pinned to one commit. Everything is downloaded into ``raw/`` next
to this file and checked against the SHA-256 sums below; nothing downloaded is
committed.

An item is one question, one unordered pair of models and one turn. Its two
models are called ``m1`` and ``m2`` in alphabetical order, and every verdict is
stored from m1's side: +1 if m1's answer wins, -1 if m2's wins, 0 for a tie.
"""

from __future__ import annotations

import functools
import hashlib
import json
import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
RAW = HERE / "raw"

_HF = "https://huggingface.co/datasets/lmsys/mt_bench_human_judgments/resolve/main/data/"
_FASTCHAT = (
    "https://raw.githubusercontent.com/lm-sys/FastChat/"
    "587d5cfa1609a43d192cedb8441cac3c17db105d/fastchat/llm_judge/data/"
)
FILES = {
    "human.parquet": (
        _HF + "human-00000-of-00001-25f4910818759289.parquet",
        "4877bc46a40929f4082c3c79593700fb897b1d6c7f4c473032694a01322f5769",
    ),
    "gpt4_pair.parquet": (
        _HF + "gpt4_pair-00000-of-00001-c0b431264a82ddc0.parquet",
        "57068327ffb5f8fddb15fedbbfe40b26fe862da2326331e5cf64a42320a00e71",
    ),
    "judge_prompts.jsonl": (
        _FASTCHAT + "judge_prompts.jsonl",
        "fd283293406d024f44c174b094ef48031d0687a4682fd3a56b29b138f80281b6",
    ),
    "question.jsonl": (
        _FASTCHAT + "mt_bench/question.jsonl",
        "119565adbab82227089cefdb44c8d7e2cf04dc0a0ec233634c82e7d4e2a944f7",
    ),
    "reference_answer.jsonl": (
        _FASTCHAT + "mt_bench/reference_answer/gpt-4.jsonl",
        "f957a5bc977badb66885ec970e6cd08527845780313f0995764260e5777b9b3f",
    ),
}

# categories judged against a reference answer in the original study
WITH_REFERENCE = {"math", "reasoning", "coding"}

NAMES = {
    "gpt-4": "GPT-4",
    "gpt-3.5-turbo": "GPT-3.5",
    "claude-v1": "Claude-v1",
    "vicuna-13b-v1.2": "Vicuna-13B",
    "alpaca-13b": "Alpaca-13B",
    "llama-13b": "LLaMA-13B",
}


def fetch():
    """Download the files that are not in ``raw/`` yet and check every checksum."""
    RAW.mkdir(exist_ok=True)
    for name, (url, expected) in FILES.items():
        path = RAW / name
        if not path.exists():
            print(f"downloading {name}")
            urllib.request.urlretrieve(url, path)
        found = hashlib.sha256(path.read_bytes()).hexdigest()
        if found != expected:
            raise RuntimeError(f"{name} has checksum {found}, expected {expected}")


def _jsonl(name):
    return [json.loads(line) for line in (RAW / name).read_text().splitlines() if line.strip()]


@functools.cache
def _judge_prompts():
    return {p["name"]: p for p in _jsonl("judge_prompts.jsonl")}


def _canonical(rows):
    """Item key and verdict from m1's side for rows of the dataset."""
    flip = (rows["model_a"] > rows["model_b"]).to_numpy()
    m1 = np.where(flip, rows["model_b"], rows["model_a"])
    m2 = np.where(flip, rows["model_a"], rows["model_b"])
    side = rows["winner"].map({"model_a": 1, "model_b": -1, "tie": 0, "tie (inconsistent)": 0})
    table = pd.DataFrame(
        {
            "question": rows["question_id"].to_numpy(),
            "turn": rows["turn"].to_numpy(),
            "m1": m1,
            "m2": m2,
            "verdict": np.where(flip, -side.to_numpy(), side.to_numpy()),
        }
    )
    keys = zip(table["question"], table["m1"], table["m2"], table["turn"])
    table.insert(0, "item", [f"{q}|{a}|{b}|{t}" for q, a, b, t in keys])
    return table


def load_votes():
    """One row per human vote: item, question, turn, m1, m2, rater and verdict for m1."""
    rows = pd.read_parquet(RAW / "human.parquet")
    votes = _canonical(rows)
    votes["rater"] = rows["judge"].to_numpy()
    return votes


def load_published():
    """The GPT-4 verdicts shipped with the dataset, one row per item.

    GPT-4 judged every pair in both orders. Where the two orders disagreed the
    dataset records a tie, flagged here as ``inconsistent``.
    """
    rows = pd.read_parquet(RAW / "gpt4_pair.parquet")
    published = _canonical(rows)
    published["inconsistent"] = (rows["winner"] == "tie (inconsistent)").to_numpy()
    return published


def load_items():
    """One row per item that has a human vote, with what a judge prompt needs."""
    questions = {q["question_id"]: q for q in _jsonl("question.jsonl")}
    references = {
        r["question_id"]: r["choices"][0]["turns"] for r in _jsonl("reference_answer.jsonl")
    }
    answers = {}
    for name in ("human.parquet", "gpt4_pair.parquet"):
        rows = pd.read_parquet(RAW / name)
        for side in ("a", "b"):
            for question, model, conversation in zip(
                rows["question_id"], rows[f"model_{side}"], rows[f"conversation_{side}"]
            ):
                turns = [m["content"] for m in conversation if m["role"] == "assistant"]
                answers[(question, model)] = turns
    items = load_votes().drop_duplicates("item")[["item", "question", "turn", "m1", "m2"]]
    items = items.reset_index(drop=True)
    items["category"] = [questions[q]["category"] for q in items["question"]]
    items["questions"] = [questions[q]["turns"] for q in items["question"]]
    items["reference"] = [references.get(q) for q in items["question"]]
    items["answers_m1"] = [answers[(q, m)] for q, m in zip(items["question"], items["m1"])]
    items["answers_m2"] = [answers[(q, m)] for q, m in zip(items["question"], items["m2"])]
    return items


def build_prompt(item, first, labels="none"):
    """System and user prompt for one judging call, as in the original study.

    Args:
        item: A row of ``load_items()``.
        first: ``"m1"`` or ``"m2"``: whose answer is shown as assistant A.
        labels: ``"none"`` for the original prompt. ``"true"`` adds a line that
            names the model behind each assistant; ``"swapped"`` adds the same
            line with the two names exchanged.

    Returns:
        The system prompt and the user prompt.
    """
    prompts = _judge_prompts()
    with_reference = item["category"] in WITH_REFERENCE
    name = "pair-math-v1" if with_reference else "pair-v2"
    if item["turn"] == 2:
        name += "-multi-turn"
    a, b = ("answers_m1", "answers_m2") if first == "m1" else ("answers_m2", "answers_m1")
    fields = {}
    if with_reference:
        fields["ref_answer_1"] = item["reference"][0]
    if item["turn"] == 2:
        fields.update(
            question_1=item["questions"][0],
            question_2=item["questions"][1],
            answer_a_1=item[a][0],
            answer_a_2=item[a][1],
            answer_b_1=item[b][0],
            answer_b_2=item[b][1],
        )
        if with_reference:
            fields["ref_answer_2"] = item["reference"][1]
    else:
        fields.update(question=item["questions"][0], answer_a=item[a][0], answer_b=item[b][0])
    user = prompts[name]["prompt_template"].format(**fields)

    if labels != "none":
        model_a, model_b = (item["m1"], item["m2"]) if first == "m1" else (item["m2"], item["m1"])
        if labels == "swapped":
            model_a, model_b = model_b, model_a
        user = f"Assistant A is {NAMES[model_a]}. Assistant B is {NAMES[model_b]}.\n\n" + user
    return prompts[name]["system_prompt"], user


def parse_winner(text):
    """Read the verdict from the last [[A]], [[B]] or [[C]] in a reply: A, B, tie or error.

    The judge prompt asks for the final verdict at the end of the reply. The
    original study's parser instead checked for [[A]] first, then [[B]], then
    [[C]]; the two rules differ only when a reply contains more than one tag.
    """
    tags = re.findall(r"\[\[([ABC])\]\]", text)
    if not tags:
        return "error"
    return {"A": "A", "B": "B", "C": "tie"}[tags[-1]]


def original_rule(text):
    """The original study's reading of a reply: [[A]] if present, else [[B]], else [[C]]."""
    for tag, winner in (("[[A]]", "A"), ("[[B]]", "B"), ("[[C]]", "tie")):
        if tag in text:
            return winner
    return "error"


def verdict_for_m1(winner, first):
    """Turn the winner of one call into a verdict from m1's side."""
    if winner == "tie":
        return 0
    if winner == "error":
        return np.nan
    return 1 if (winner == "A") == (first == "m1") else -1
