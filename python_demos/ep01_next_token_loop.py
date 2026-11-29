"""
Episode 1 — the next-token loop, in miniature.

An LLM generates text with a loop:

    1. look at the text so far
    2. produce a probability for every possible next token
    3. pick one token according to those probabilities
    4. append it to the text, and go back to step 1

This program runs exactly that loop. The only difference from a real LLM is
step 2: instead of a neural network with billions of parameters, our "model" is
a table that simply COUNTS which word followed which in a tiny training text
(a so-called bigram model). It only ever looks at the single previous word, so
its output is crude — but the generation loop is the real thing.

Run:  python python_demos/ep01_next_token_loop.py [start_word] [seed]
"""
from __future__ import annotations

import random
import sys
from collections import Counter, defaultdict

TRAINING_TEXT = """
the cat sat on the mat . the dog sat on the floor . the cat saw the dog .
the dog saw the cat on the mat . the cat ran to the sofa . the dog ran to the door .
the cat sat on the sofa . the dog sat on the mat . the cat purred on the mat .
the dog barked at the cat . the cat looked at the moon . the dog looked at the cat .
"""


def tokenize(text: str) -> list[str]:
    """Our toy tokenizer: one token per word (real tokenizers are covered in Episode 8)."""
    return text.split()


def train(tokens: list[str]) -> dict[str, Counter]:
    """'Training' = counting. counts[a][b] is how often token b followed token a."""
    counts: dict[str, Counter] = defaultdict(Counter)
    for current, following in zip(tokens, tokens[1:]):
        counts[current][following] += 1
    return counts


def next_token_probabilities(counts: dict[str, Counter], current: str) -> dict[str, float]:
    """Step 2 of the loop: a probability for every possible next token."""
    followers = counts[current]
    total = sum(followers.values())
    return {tok: n / total for tok, n in followers.most_common()}


def generate(counts: dict[str, Counter], start: str, n_tokens: int, rng: random.Random, verbose: bool = True) -> list[str]:
    text = [start]
    for step in range(1, n_tokens + 1):
        probs = next_token_probabilities(counts, text[-1])            # step 2
        if not probs:                                                 # nothing ever followed this token
            break
        choice = rng.choices(list(probs), weights=list(probs.values()))[0]   # step 3
        if verbose:
            shown = ", ".join(f"{t!r}: {p:.0%}" for t, p in probs.items())
            print(f"  step {step:2d}  after {text[-1]!r:9s} → {{{shown}}}  → picked {choice!r}")
        text.append(choice)                                           # step 4
    return text


if __name__ == "__main__":
    start = sys.argv[1] if len(sys.argv) > 1 else "the"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0

    tokens = tokenize(TRAINING_TEXT)
    model = train(tokens)
    vocabulary = sorted(set(tokens))
    print(f"training text: {len(tokens)} tokens, vocabulary of {len(vocabulary)} distinct tokens")
    print(f"vocabulary: {vocabulary}\n")

    print("What does the model predict after 'the'?")
    for tok, p in next_token_probabilities(model, "the").items():
        print(f"  {tok:6s} {p:6.1%}  {'█' * round(p * 40)}")

    print(f"\nGenerating 14 tokens starting from {start!r} (seed {seed}):")
    out = generate(model, start, 14, random.Random(seed))
    print("\nresult:", " ".join(out))
    print("\nTry a different seed: the probabilities stay the same, but the choices differ.")
