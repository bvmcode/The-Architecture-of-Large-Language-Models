"""
Episode 8 — Tokenization and Embeddings
=======================================

Everything shown on screen in Episode 8, reproduced in plain Python.

    .venv/bin/python python_demos/ep08_tokenization_and_embeddings.py

Sections
  1. Byte Pair Encoding (BPE) from scratch on a tiny corpus: train + encode
  2. Real GPT-2 tokenizations (via the `tiktoken` library)
  3. The embedding table is a matrix: lookup by row  ==  one-hot vector × matrix
  4. How many parameters live in GPT-2 small's embedding tables
  5. Similarity between embeddings (cosine) on a small HAND-MADE, ILLUSTRATIVE table
  6. Positional information: learned positions (added) and the sinusoidal encoding
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
import torch

np.set_printoptions(precision=3, suppress=True)


def banner(title: str) -> None:
    print("\n" + "=" * 76 + f"\n{title}\n" + "=" * 76)


# ============================================================================
# 1. Byte Pair Encoding from scratch
# ============================================================================
# The tiny corpus is the classic example of Sennrich, Haddow & Birch (2016):
# four words and how often each occurs. (Simplification: the paper also appends
# an end-of-word marker to every word; we leave it out to keep the picture
# small. GPT-2 marks word boundaries differently again: the space is glued to
# the FRONT of the following word.)
CORPUS = {"low": 5, "lower": 2, "newest": 6, "widest": 3}


def count_pairs(words: dict[tuple[str, ...], int]) -> Counter:
    """Count every pair of neighbouring symbols, weighted by word frequency."""
    pairs: Counter = Counter()
    for symbols, freq in words.items():
        for a, b in zip(symbols, symbols[1:]):
            pairs[(a, b)] += freq
    return pairs


def merge_pair(symbols: tuple[str, ...], pair: tuple[str, str]) -> tuple[str, ...]:
    """Replace every occurrence of `pair` in a symbol sequence by one merged symbol."""
    out, i = [], 0
    while i < len(symbols):
        if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == pair:
            out.append(symbols[i] + symbols[i + 1])
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return tuple(out)


def train_bpe(corpus: dict[str, int], num_merges: int, verbose: bool = True):
    """Learn `num_merges` merges. Returns (ordered list of merges, vocabulary).
    When two pairs are equally frequent, max() keeps the one that was seen first."""
    words = {tuple(word): freq for word, freq in corpus.items()}   # every word as single characters
    vocab = sorted({ch for word in corpus for ch in word})         # the starting vocabulary
    merges = []
    for step in range(num_merges):
        pairs = count_pairs(words)
        best = max(pairs, key=pairs.get)      # most frequent pair
        words = {merge_pair(s, best): f for s, f in words.items()}
        merges.append(best)
        vocab.append(best[0] + best[1])
        if verbose:
            seg = "   ".join(" ".join(s) for s in words)
            print(f"  merge {step + 1:2d}: {best[0]!r:6s}+ {best[1]!r:6s}→ {best[0] + best[1]!r:9s}"
                  f"(count {pairs[best]})   vocab {len(vocab):2d}   | {seg}")
    return merges, vocab


def encode_bpe(word: str, merges: list[tuple[str, str]]) -> list[str]:
    """Tokenize a new word: start from characters, replay the merges in order."""
    symbols = tuple(word)
    for pair in merges:
        symbols = merge_pair(symbols, pair)
    return list(symbols)


def demo_bpe() -> None:
    banner("1. Byte Pair Encoding from scratch")
    print(f"  corpus (word: count) = {CORPUS}")
    words = {tuple(w): f for w, f in CORPUS.items()}
    base = sorted({ch for w in CORPUS for ch in w})
    print(f"  starting vocabulary  = {base}  ({len(base)} characters)")
    print("  pair counts before any merge:")
    for (a, b), c in sorted(count_pairs(words).items(), key=lambda kv: -kv[1]):
        print(f"    {a} {b} : {c}")
    print()
    merges, vocab = train_bpe(CORPUS, num_merges=12)   # 12 merges: every word is one token
    print("\n  The ordered list of merges IS the tokenizer.")

    six, vocab6 = train_bpe(CORPUS, num_merges=6, verbose=False)
    print(f"\n  after 6 merges: merges = {[a + '+' + b for a, b in six]}")
    print(f"                  vocabulary ({len(vocab6)}) = {vocab6}")
    token_id = {tok: i for i, tok in enumerate(vocab6)}
    for word in ("lowest", "newer", "widest", "slow"):
        pieces = encode_bpe(word, six)
        print(f"    encode({word!r:9s}) = {pieces}   ids = {[token_id[p] for p in pieces]}")
    assert encode_bpe("lowest", six) == ["low", "est"]      # a word that was NOT in the corpus
    assert encode_bpe("newer", six) == ["new", "e", "r"]


# ============================================================================
# 2. Real GPT-2 tokenizations
# ============================================================================
EXAMPLES = [
    "The cat sat on the mat",            # the course sentence
    "Tokenization",
    "unhappiness",
    "lowest",
    "cat", " cat", "Cat", " Cat",        # the leading space (and the capital) is part of the token
    "Hello, world! 12345",               # punctuation and numbers
    " run", " runs", " running",
    " tokenization", " tokenizer", " normalization",   # rare words share reusable pieces
    "The dog bites the man", "The man bites the dog",
    "The river bank", "The bank account",
]

SAMPLE_PARAGRAPH = (
    "Language models do not read letters or whole words. They read tokens. A token is a chunk "
    "of text: often a whole word, sometimes part of a word, sometimes just a punctuation mark. "
    "Common words get a token of their own, while longer or rarer words are broken into several "
    "pieces. The tokenizer was built once, before training, by repeatedly merging the most "
    "frequent pair of neighbouring symbols in a very large collection of text."
)


def demo_gpt2_tokens() -> None:
    banner("2. Real GPT-2 tokenizations (tiktoken)")
    try:
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
    except Exception as e:  # not installed / no network for the first download
        print(f"  (skipped: {e})")
        return
    for text in EXAMPLES:
        ids = enc.encode(text)
        print(f"  {text!r:28s} → {ids}\n  {'':28s}   {[enc.decode([i]) for i in ids]}")
    # the same token id whatever the sentence: input embeddings are context-free
    assert enc.encode("The river bank")[2] == enc.encode("The bank account")[1] == 3331
    assert enc.encode("The cat sat on the mat") == [464, 3797, 3332, 319, 262, 2603]

    print(f"\n  vocabulary size = {enc.n_vocab:,}  = 256 single bytes + 50,000 merges + 1 special token")
    assert enc.n_vocab == 256 + 50_000 + 1
    print("  ids 0–255 are the raw bytes; the merges follow in the order they were learned:")
    print("   ", {i: enc.decode([i]) for i in range(256, 263)})
    print(f"    id 50256 = {enc.decode([50256])!r}")

    # GPT-2 applies BPE to BYTES, so any text at all can be encoded
    print(f"  'The cat' as UTF-8 bytes: {list('The cat'.encode('utf-8'))}   'é' → {list('é'.encode('utf-8'))}")
    assert list("The cat".encode("utf-8")) == [84, 104, 101, 32, 99, 97, 116] and list("é".encode("utf-8")) == [195, 169]
    for text in ("naïve", "日本語", "🙂"):
        ids = enc.encode(text)
        print(f"  {text!r:8s} = {len(text.encode('utf-8'))} bytes → {len(ids)} tokens {ids}")
        assert enc.decode(ids) == text

    print("\n  vocabulary sizes of two later OpenAI tokenizers (also BPE):")
    for name in ("cl100k_base", "o200k_base"):
        try:
            print(f"    {name:12s} {tiktoken.get_encoding(name).n_vocab:,}")
        except Exception as e:  # needs a one-time download
            print(f"    {name:12s} (skipped: {e})")

    n_tok, n_words = len(enc.encode(SAMPLE_PARAGRAPH)), len(SAMPLE_PARAGRAPH.split())
    print(f"\n  words per token on a sample paragraph: {n_words} words, {len(SAMPLE_PARAGRAPH)} characters, "
          f"{n_tok} tokens → {n_words / n_tok:.2f} words per token")
    print("  (the usual rule of thumb for English is about 0.75; plain prose like this sample runs a little higher,")
    print("   text with rare words, names, numbers or code runs lower)")


# ============================================================================
# 3. The embedding table is a matrix
# ============================================================================
# A toy vocabulary of 6 tokens and d_model = 3. The numbers are HAND-MADE for
# illustration (chosen so that "cat" and "dog" point in similar directions);
# in a real model they are learned.
TOY_VOCAB = ["the", "cat", "sat", "on", "mat", "dog"]
E = np.array([
    [0.1, -0.4,  0.2],    # 0  the
    [0.9,  0.3, -0.5],    # 1  cat
    [-0.3, 0.8,  0.4],    # 2  sat
    [0.0, -0.6,  0.7],    # 3  on
    [0.4,  0.1,  0.9],    # 4  mat
    [0.8,  0.4, -0.4],    # 5  dog
])


def demo_embedding_lookup() -> None:
    banner("3. Embedding lookup = one-hot vector × embedding matrix")
    vocab_size, d_model = E.shape
    print(f"  toy vocabulary = {TOY_VOCAB}\n  E has shape (vocab_size, d_model) = {E.shape}\n{E}")

    token_id = 1                                  # "cat"
    one_hot = np.zeros(vocab_size)
    one_hot[token_id] = 1.0                       # [0, 1, 0, 0, 0, 0]
    by_index = E[token_id]            # the lookup: take row 1
    by_matmul = one_hot @ E           # (1 × 6) times (6 × 3) → (1 × 3)
    assert np.array_equal(by_index, by_matmul)
    print(f"\n  E[{token_id}]              = {by_index}")
    print(f"  one_hot           = {one_hot}")
    print(f"  one_hot @ E       = {by_matmul}")
    print("  ✓ indexing a row and multiplying by a one-hot vector give the same result")

    ids = [0, 1, 2, 3, 0, 4]                      # the cat sat on the mat
    X = E[ids]                                    # one row per token
    print(f"\n  ids = {ids}  ({' '.join(TOY_VOCAB[i] for i in ids)})")
    print(f"  E[ids] has shape (sequence length, d_model) = {X.shape}\n{X}")
    assert np.array_equal(X[0], X[4])             # "the" twice → the same vector twice (context-free)

    # the same thing with PyTorch's embedding layer
    emb = torch.nn.Embedding(vocab_size, d_model)
    with torch.no_grad():
        emb.weight.copy_(torch.tensor(E, dtype=torch.float32))
    out = emb(torch.tensor(ids))
    assert torch.allclose(out, torch.tensor(X, dtype=torch.float32))
    print(f"  ✓ torch.nn.Embedding({vocab_size}, {d_model}) returns the same rows; output shape {tuple(out.shape)}")
    print(f"    emb.weight.requires_grad = {emb.weight.requires_grad}  (the table is a learnable parameter)")

    # real size: GPT-2 small
    emb = torch.nn.Embedding(50_257, 768)   # the table E
    ids = torch.tensor([464, 3797, 3332, 319, 262, 2603])
    x = emb(ids)                            # one row per token
    print(x.shape)                          # torch.Size([6, 768])
    assert x.shape == (6, 768) and emb.weight.numel() == 38_597_376

    # the table learns: it starts random, and one gradient-descent step changes ONLY the rows that were used
    torch.manual_seed(0)
    table = torch.nn.Embedding(vocab_size, d_model)       # random initial values
    before = table.weight.detach().clone()
    used = torch.tensor([1, 5])                           # the tokens in this (tiny) training example
    loss = table(used).pow(2).sum()                       # a stand-in loss that depends on rows 1 and 5
    loss.backward()                                       # backpropagation: gradient for every entry of the table
    with torch.no_grad():
        table.weight -= 0.1 * table.weight.grad           # gradient descent, learning rate 0.1
    after = table.weight.detach()
    print("  a randomly initialised table (seed 0), before → after one update that used tokens 1 and 5:")
    for i in range(vocab_size):
        mark = "  ← updated" if not torch.equal(before[i], after[i]) else ""
        print(f"    row {i}: {np.round(before[i].numpy(), 2)} → {np.round(after[i].numpy(), 2)}{mark}")
    changed = (after != before).any(dim=1).tolist()
    assert changed == [False, True, False, False, False, True]


# ============================================================================
# 4. Parameter counts — GPT-2 small
# ============================================================================
def demo_parameter_counts() -> None:
    banner("4. Parameters in GPT-2 small's embedding tables")
    vocab, d_model, n_ctx, n_layer, d_ff = 50_257, 768, 1_024, 12, 3_072
    token_table = vocab * d_model
    position_table = n_ctx * d_model
    # one transformer block (details in Episodes 10–11): 2 layer norms, attention, feed-forward
    block = (2 * d_model) * 2 \
        + (d_model * 3 * d_model + 3 * d_model) + (d_model * d_model + d_model) \
        + (d_model * d_ff + d_ff) + (d_ff * d_model + d_model)
    total = token_table + position_table + n_layer * block + 2 * d_model   # output layer reuses the token table
    print(f"  token embedding table    {vocab:,} × {d_model} = {token_table:,}")
    print(f"  position embedding table {n_ctx:,} × {d_model}  = {position_table:,}")
    print(f"  whole model                              = {total:,}")
    print(f"  token table share of all parameters      = {100 * token_table / total:.1f}%")
    assert token_table == 38_597_376 and position_table == 786_432 and total == 124_439_808


# ============================================================================
# 5. Similarity in embedding space (ILLUSTRATIVE, hand-made numbers)
# ============================================================================
def cosine(u: np.ndarray, v: np.ndarray) -> float:
    """cos = (u · v) / (|u| |v|): 1 = same direction, 0 = unrelated, −1 = opposite."""
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))


# A hand-drawn 2-D "map" used for the animation. NOT real model data.
MAP_2D = {
    "man": (1.0, 1.0), "woman": (1.2, 2.6), "king": (3.6, 1.4), "queen": (3.9, 2.9),
    "cat": (7.0, 4.6), "dog": (7.6, 4.2), "horse": (7.9, 5.0),
    "Paris": (6.4, 1.2), "London": (7.2, 0.8), "Tokyo": (7.1, 1.6),
    "ran": (3.0, 5.0), "walked": (3.7, 5.3), "sat": (2.6, 5.6),
}


def demo_similarity() -> None:
    banner("5. Similarity between embeddings — ILLUSTRATIVE hand-made numbers, not a real model")
    cat, dog, on = E[1], E[5], E[3]
    print(f"  cat = {cat}   dog = {dog}   on = {on}")
    print(f"  cat · dog = {cat @ dog:.2f}   |cat| = {np.linalg.norm(cat):.3f}   |dog| = {np.linalg.norm(dog):.3f}")
    print(f"  cosine(cat, dog) = {cosine(cat, dog):.3f}")
    print(f"  cat · on  = {cat @ on:.2f}   |on| = {np.linalg.norm(on):.3f}")
    print(f"  cosine(cat, on)  = {cosine(cat, on):.3f}")

    pts = {w: np.array(p) for w, p in MAP_2D.items()}
    target = pts["king"] - pts["man"] + pts["woman"]
    ranked = sorted((w for w in pts if w not in ("king", "man", "woman")),
                    key=lambda w: np.linalg.norm(pts[w] - target))
    print(f"\n  2-D illustrative map: king − man + woman = {target}   (queen is at {pts['queen']})")
    print(f"  nearest remaining word: {ranked[0]!r} (distance {np.linalg.norm(pts[ranked[0]] - target):.2f})")
    assert ranked[0] == "queen"


# ============================================================================
# 6. Positional information
# ============================================================================
# A toy learned position table: one row per POSITION (hand-made numbers again).
P = np.array([
    [0.0,  0.1, -0.1],    # position 0
    [0.1, -0.2,  0.3],    # position 1
    [-0.2, 0.0,  0.2],    # position 2
    [0.3,  0.3, -0.2],    # position 3
    [-0.3, 0.2,  0.4],    # position 4
    [0.2, -0.1,  0.0],    # position 5
])


def sinusoidal_encoding(num_positions: int, d_model: int) -> np.ndarray:
    """PE[pos, 2i] = sin(pos / 10000^(2i/d_model)),  PE[pos, 2i+1] = cos(same angle)."""
    pe = np.zeros((num_positions, d_model))
    pos = np.arange(num_positions)[:, None]               # column of positions 0, 1, 2, …
    two_i = np.arange(0, d_model, 2)[None, :]             # even dimension numbers 0, 2, 4, …
    angle = pos / 10000 ** (two_i / d_model)
    pe[:, 0::2] = np.sin(angle)                           # even dimensions
    pe[:, 1::2] = np.cos(angle)                           # odd dimensions
    return pe


def demo_positions() -> None:
    banner("6. Positional information")
    ids = [0, 1, 2, 3, 0, 4]                              # the cat sat on the mat
    tok = E[ids]                                          # token embeddings,    shape (6, 3)
    pos = P[np.arange(len(ids))]                          # position embeddings, shape (6, 3)
    x = tok + pos                                         # what enters the first transformer layer
    print("  learned positions (toy numbers):  x = token_embedding + position_embedding")
    for t, (i, a, b, c) in enumerate(zip(ids, tok, pos, x)):
        print(f"    position {t}  {TOY_VOCAB[i]:4s} {a} + {b} = {c}")
    assert not np.allclose(x[0], x[4])                    # "the" at position 0 ≠ "the" at position 4
    print(f"  x has shape (sequence length, d_model) = {x.shape}")
    print(f"  GPT-2 small: position table 1,024 × 768 = {1024 * 768:,} parameters")

    # without positions, a sentence is just a bag of vectors
    a = sorted(map(tuple, E[[5, 2, 1]].tolist()))         # "dog sat cat"
    b = sorted(map(tuple, E[[1, 2, 5]].tolist()))         # "cat sat dog"
    assert a == b
    print("  ✓ without positions, 'dog sat cat' and 'cat sat dog' are the same set of vectors")

    print("\n  sinusoidal encoding, d_model = 4 (10000^(2i/d_model) is 1 for i = 0 and 100 for i = 1):")
    pe = sinusoidal_encoding(4, 4)
    for p_, row in enumerate(pe):
        print(f"    PE(pos = {p_}) = {row}")
    assert np.allclose(pe[1], [math.sin(1), math.cos(1), math.sin(0.01), math.cos(0.01)])
    big = sinusoidal_encoding(64, 32)
    print(f"  the matrix drawn as a heatmap in the episode: shape {big.shape} (positions × dimensions), "
          f"values in [{big.min():.2f}, {big.max():.2f}]")
    print(f"  wavelength of dimension pair i: 2π·10000^(2i/d_model) → i = 0: {2 * math.pi:.2f} positions, "
          f"i = 15 (d_model = 32): {2 * math.pi * 10000 ** (30 / 32):,.0f} positions")


if __name__ == "__main__":
    demo_bpe()
    demo_gpt2_tokens()
    demo_embedding_lookup()
    demo_parameter_counts()
    demo_similarity()
    demo_positions()
    print("\nAll checks passed.")
