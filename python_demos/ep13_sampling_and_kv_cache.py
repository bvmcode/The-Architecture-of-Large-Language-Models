"""
Episode 13 — From a Trained Model to a Chatbot: Inference and Generation

Everything a trained language model does at inference time, written from
scratch as small functions:

    1. the course's next-token distribution (logits -> softmax)
    2. greedy decoding
    3. sampling from a distribution
    4. temperature
    5. top-k sampling
    6. top-p (nucleus) sampling
    7. repetition penalty
    8. the generation loop, with a stop token and a maximum length
    9. a chat template: a conversation flattened into one sequence
   10. context window: what is kept when a sequence is too long
   11. the KV cache: a small causal self-attention stack generated from with
       and without a cache -- identical outputs, very different amounts of work

Run with:
    .venv/bin/python python_demos/ep13_sampling_and_kv_cache.py

Every number shown in Episode 13 is printed by this file. The next-token
logits are the course's ILLUSTRATIVE example; they are not the output of a real
model.
"""
from __future__ import annotations

import math
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import course_examples as course      # the canonical numbers of the course
except ModuleNotFoundError:               # e.g. when this file is run from an episode's code/ folder
    course = None

torch.set_default_dtype(torch.float64)    # exact comparisons between cached and uncached runs

CANDIDATES = [" mat", " floor", " sofa", " roof", " moon"]
LOGITS = [3.2, 2.1, 1.4, 0.3, -1.0]       # illustrative logits for "The cat sat on the ___"
STOP = "<|endoftext|>"                    # the stop token (end of sequence)


def heading(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def show(probs: list[float], digits: int = 3) -> str:
    return "[" + ", ".join(f"{p:.{digits}f}" for p in probs) + "]"


# -----------------------------------------------------------------------------
# The building blocks of next-token selection
# -----------------------------------------------------------------------------
def softmax(logits: list[float]) -> list[float]:
    """p_i = e^(z_i) / sum_j e^(z_j)"""
    m = max(logits)                                   # subtracting the max changes nothing, avoids overflow
    exps = [math.exp(z - m) for z in logits]
    total = sum(exps)
    return [e / total for e in exps]


def apply_temperature(logits: list[float], T: float) -> list[float]:
    """Divide every logit by the temperature T (before the softmax)."""
    return [z / T for z in logits]


def greedy(probs: list[float]) -> int:
    """Greedy decoding: the index of the most probable token (argmax)."""
    return max(range(len(probs)), key=lambda i: probs[i])


def sample(probs: list[float], rng: random.Random) -> int:
    """Draw one index at random, index i with probability probs[i]."""
    u = rng.random()                                  # a uniform random number in [0, 1)
    cumulative = 0.0
    for i, p in enumerate(probs):
        cumulative += p
        if u < cumulative:                            # u landed inside token i's slice of [0, 1)
            return i
    return len(probs) - 1                             # guard against round-off


def top_k_filter(probs: list[float], k: int) -> list[float]:
    """Keep the k most probable tokens, set the rest to 0, renormalise."""
    keep = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:k]
    kept = [p if i in keep else 0.0 for i, p in enumerate(probs)]
    total = sum(kept)
    return [p / total for p in kept]


def top_p_filter(probs: list[float], p: float) -> list[float]:
    """Keep the smallest set of most-probable tokens whose cumulative probability reaches p; renormalise."""
    order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
    keep, cumulative = [], 0.0
    for i in order:
        keep.append(i)
        cumulative += probs[i]
        if cumulative >= p:                           # the nucleus is complete
            break
    kept = [q if i in keep else 0.0 for i, q in enumerate(probs)]
    total = sum(kept)
    return [q / total for q in kept]


def repetition_penalty(logits: list[float], seen: set[int], penalty: float) -> list[float]:
    """Lower the logit of every token that has already appeared.
    Positive logits are divided by the penalty, negative ones multiplied -- both moves make the token less likely."""
    out = list(logits)
    for i in seen:
        out[i] = out[i] / penalty if out[i] > 0 else out[i] * penalty
    return out


# -----------------------------------------------------------------------------
# A toy "trained model" for the generation loop
# -----------------------------------------------------------------------------
# A stand-in for a trained network: a table of ILLUSTRATIVE logits that looks only
# at the last token (a real LLM looks at the whole context). The row for " the"
# is the course's next-token example. Every candidate is itself a row of the
# table, so the loop can run for as long as we like.
_NOUN = [".", " and", " under", " on", " sat"]
_NOUN_LOGITS = [2.9, 2.2, 0.2, 0.1, -0.8]
TOY_MODEL: dict[str, tuple[list[str], list[float]]] = {
    "The":     ([" cat", " dog", " mat", " moon", " sofa"], [2.8, 2.3, 0.9, 0.6, 0.2]),
    " The":    ([" cat", " dog", " mat", " moon", " sofa"], [2.8, 2.3, 0.9, 0.6, 0.2]),
    " cat":    ([" sat", " slept", " and", ".", " on"], [3.0, 2.2, 1.0, 0.4, -0.3]),
    " dog":    ([" slept", " sat", " and", ".", " on"], [2.6, 2.5, 1.0, 0.5, -0.3]),
    " sat":    ([" on", " under", " and", ".", " a"], [3.0, 1.8, 1.1, 0.6, -0.4]),
    " slept":  ([" on", " under", ".", " and", " a"], [2.7, 2.1, 1.3, 1.0, -0.5]),
    " on":     ([" the", " a", " mat", " and", "."], [3.4, 2.2, 0.3, -0.6, -1.0]),
    " under":  ([" the", " a", " mat", " and", "."], [3.1, 2.4, 0.2, -0.6, -1.0]),
    " the":    (CANDIDATES, LOGITS),
    " a":      ([" mat", " sofa", " roof", " dog", " cat"], [2.6, 2.2, 1.5, 1.0, 0.9]),
    " mat":    (_NOUN, _NOUN_LOGITS),
    " floor":  (_NOUN, _NOUN_LOGITS),
    " sofa":   (_NOUN, _NOUN_LOGITS),
    " roof":   (_NOUN, _NOUN_LOGITS),
    " moon":   (_NOUN, _NOUN_LOGITS),
    ".":       ([STOP, " The", " and", " the", " a"], [2.6, 1.9, 0.3, 0.0, -0.4]),
    " and":    ([" the", " a", " sat", " slept", " on"], [2.9, 2.0, 1.2, 1.0, 0.1]),
}


def toy_model(tokens: list[str], table: dict = TOY_MODEL) -> tuple[list[str], list[float]]:
    """'Forward pass' of the toy model: candidates and logits for the next token."""
    return table[tokens[-1]]


def next_token(tokens: list[str], rng: random.Random | None = None, *, temperature: float = 1.0,
               top_k: int | None = None, top_p: float | None = None, penalty: float = 1.0,
               table: dict = TOY_MODEL) -> tuple[list[str], list[float], int]:
    """One decoding step: forward pass, then the chain that turns logits into ONE chosen token.
    rng=None means greedy decoding. Returns the candidates, the final probabilities and the chosen index."""
    cands, logits = toy_model(tokens, table)
    seen = {i for i, c in enumerate(cands) if c in tokens}
    logits = repetition_penalty(logits, seen, penalty)
    logits = apply_temperature(logits, temperature)
    probs = softmax(logits)
    if top_k is not None:
        probs = top_k_filter(probs, top_k)
    if top_p is not None:
        probs = top_p_filter(probs, top_p)
    i = greedy(probs) if rng is None else sample(probs, rng)
    return cands, probs, i


def generate(prompt: list[str], rng: random.Random | None = None, *, max_new_tokens: int = 20,
             verbose: bool = False, **settings) -> tuple[list[str], str]:
    """The autoregressive loop. Returns the generated tokens and the reason generation stopped."""
    tokens = list(prompt)
    new: list[str] = []
    while len(new) < max_new_tokens:                          # limit 1: a maximum length
        cands, probs, i = next_token(tokens, rng, **settings)
        if verbose:
            print(f"    after {''.join(tokens)!r:28s} " + "  ".join(f"{c!r} {p:.3f}" for c, p in zip(cands, probs))
                  + f"   -> {cands[i]!r}")
        if cands[i] == STOP:                                  # limit 2: the stop token
            return new, "stop token"
        tokens.append(cands[i])                               # feed the model's own output back in
        new.append(cands[i])
    return new, "max_new_tokens"


# -----------------------------------------------------------------------------
# A chat template: a conversation becomes ONE sequence
# -----------------------------------------------------------------------------
def chat_template(messages: list[dict]) -> str:
    """Flatten a conversation into one string, in the ChatML style used by several model families:
    every turn is wrapped in <|im_start|>role ... <|im_end|>, and the string ends with an OPEN assistant turn."""
    text = ""
    for m in messages:
        text += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
    return text + "<|im_start|>assistant\n"          # the model continues from here


# -----------------------------------------------------------------------------
# The KV cache: a small causal self-attention stack
# -----------------------------------------------------------------------------
class TinyStack:
    """A decoder-only transformer with random weights (pre-norm blocks, learned positions).
    It is not trained: we only compare HOW MUCH is computed, not the quality of the text."""

    def __init__(self, vocab: int = 50, d_model: int = 64, n_layers: int = 4, n_heads: int = 4,
                 max_len: int = 512, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        r = lambda *shape: torch.randn(*shape, generator=g) / math.sqrt(shape[0])   # noqa: E731
        self.d_model, self.n_layers, self.n_heads, self.d_head = d_model, n_layers, n_heads, d_model // n_heads
        self.max_len = max_len
        self.tok_emb = torch.randn(vocab, d_model, generator=g)
        self.pos_emb = torch.randn(max_len, d_model, generator=g)
        self.layers = [{"W_Q": r(d_model, d_model), "W_K": r(d_model, d_model), "W_V": r(d_model, d_model),
                        "W_O": r(d_model, d_model), "W_1": r(d_model, 4 * d_model), "W_2": r(4 * d_model, d_model)}
                       for _ in range(n_layers)]
        self.W_out = r(d_model, vocab)
        self.reset_counters()

    def reset_counters(self) -> None:
        self.kv_rows = 0        # how many key vectors (and as many value vectors) were computed
        self.scores = 0         # how many query-key attention scores were computed
        self.token_passes = 0   # how many token positions were pushed through a block

    def new_cache(self) -> list[dict]:
        empty = torch.zeros(0, self.d_model)
        return [{"K": empty, "V": empty} for _ in range(self.n_layers)]

    @staticmethod
    def norm(x: torch.Tensor) -> torch.Tensor:
        return (x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True)

    def attention(self, x_new: torch.Tensor, layer: dict, cache: dict) -> torch.Tensor:
        """Causal multi-head self-attention for the NEW tokens only.
        x_new: (n_new, d_model). cache holds the keys and values of all EARLIER tokens of this layer."""
        n_new, n_old = x_new.shape[0], cache["K"].shape[0]
        q = x_new @ layer["W_Q"]                        # queries of the new tokens
        k = x_new @ layer["W_K"]                        # keys of the new tokens
        v = x_new @ layer["W_V"]                        # values of the new tokens
        cache["K"] = torch.cat([cache["K"], k])         # append them to the cache
        cache["V"] = torch.cat([cache["V"], v])
        K, V = cache["K"], cache["V"]                   # keys and values of ALL tokens so far
        t = K.shape[0]
        self.kv_rows += n_new
        split = lambda m: m.view(m.shape[0], self.n_heads, self.d_head).transpose(0, 1)   # noqa: E731  (heads, tokens, d_head)
        scores = split(q) @ split(K).transpose(1, 2) / math.sqrt(self.d_head)             # (heads, n_new, t)
        self.scores += self.n_heads * n_new * t
        # causal mask: new token i (absolute position n_old + i) may not look at later positions
        future = torch.arange(t)[None, :] > (n_old + torch.arange(n_new))[:, None]
        weights = torch.softmax(scores.masked_fill(future, float("-inf")), dim=-1)
        out = (weights @ split(V)).transpose(0, 1).reshape(n_new, self.d_model)           # merge the heads
        return out @ layer["W_O"]

    def forward(self, new_ids: list[int], cache: list[dict]) -> torch.Tensor:
        """Run ONLY the new tokens through every layer, attending over the cache.
        With an empty cache and the whole sequence as `new_ids`, this is an ordinary full forward pass.
        Returns the logits at every new position: (n_new, vocab)."""
        n_old = cache[0]["K"].shape[0]
        pos = torch.arange(n_old, n_old + len(new_ids))
        x = self.tok_emb[torch.tensor(new_ids)] + self.pos_emb[pos]
        for layer, layer_cache in zip(self.layers, cache):
            x = x + self.attention(self.norm(x), layer, layer_cache)             # x = x + Attention(Norm(x))
            x = x + torch.nn.functional.gelu(self.norm(x) @ layer["W_1"]) @ layer["W_2"]   # x = x + FeedForward(Norm(x))
            self.token_passes += len(new_ids)
        return self.norm(x) @ self.W_out


def generate_without_cache(model: TinyStack, prompt: list[int], n_new: int) -> tuple[list[int], list[torch.Tensor]]:
    """Every step runs the WHOLE sequence through the model again."""
    ids, all_logits = list(prompt), []
    for _ in range(n_new):
        logits = model.forward(ids, model.new_cache())[-1]     # nothing is kept from the previous step
        all_logits.append(logits)
        ids.append(int(logits.argmax()))                       # greedy, so both versions are deterministic
    return ids, all_logits


def generate_with_cache(model: TinyStack, prompt: list[int], n_new: int) -> tuple[list[int], list[torch.Tensor]]:
    """Prefill once, then one new token per step."""
    ids, all_logits = list(prompt), []
    cache = model.new_cache()
    logits = model.forward(ids, cache)[-1]                     # PREFILL: the whole prompt, in one pass
    for _ in range(n_new):
        all_logits.append(logits)
        ids.append(int(logits.argmax()))
        logits = model.forward(ids[-1:], cache)[-1]            # DECODE: only the newest token
    return ids, all_logits


# =============================================================================
if __name__ == "__main__":
    # ------------------------------------------------------------------ 1
    heading("1. The course's next-token distribution   prompt: 'The cat sat on the'   (illustrative logits)")
    probs = softmax(LOGITS)
    for c, z, p in zip(CANDIDATES, LOGITS, probs):
        print(f"  {c!r:9s} logit {z:5.1f}   probability {p:.3f}")
    print(f"  sum of probabilities = {sum(probs):.3f}")
    if course is not None:
        assert CANDIDATES == course.NEXT_TOKEN["candidates"] and LOGITS == course.NEXT_TOKEN["logits"]
        assert all(abs(a - b) < 1e-12 for a, b in zip(probs, course.softmax(LOGITS)))
        print("  ✓ matches course_examples.softmax")

    # ------------------------------------------------------------------ 2
    heading("2. Greedy decoding: always take the most probable token")
    g = greedy(probs)
    print(f"  argmax of {show(probs)} is index {g}: {CANDIDATES[g]!r}  (p = {probs[g]:.3f})")
    print("  run it again and you get the same token: greedy decoding is deterministic")

    # ------------------------------------------------------------------ 3
    heading("3. Sampling: draw a token at random, in proportion to its probability")
    cum, acc = [], 0.0
    for p in probs:
        acc += p
        cum.append(acc)
    print(f"  cumulative probabilities: {show(cum)}")
    print("  slices of the interval [0, 1): " + "  ".join(
        f"{c!r} [{a:.3f}, {b:.3f})" for c, a, b in zip(CANDIDATES, [0.0] + cum[:-1], cum)))
    SEED = 129                                        # chosen so that the first draws show three different tokens
    rng = random.Random(SEED)
    for n in range(1, 5):
        state = rng.getstate()
        u = rng.random()
        rng.setstate(state)
        i = sample(probs, rng)
        print(f"  draw {n}: u = {u:.3f}  ->  {CANDIDATES[i]!r}")
    rng = random.Random(SEED)
    counts = [0] * 5
    for _ in range(1000):
        counts[sample(probs, rng)] += 1
    print(f"  1,000 draws (seed {SEED}): " + "  ".join(f"{c!r} {n}" for c, n in zip(CANDIDATES, counts)))

    # ------------------------------------------------------------------ 4
    heading("4. Temperature: p_i = e^(z_i / T) / sum_j e^(z_j / T)")
    for T in (0.1, 0.5, 1.0, 2.0, 10.0):
        scaled = apply_temperature(LOGITS, T)
        pT = softmax(scaled)
        print(f"  T = {T:<4}  logits / T = {show(scaled, 2):40s}  probabilities = {show(pT)}")
        if course is not None:
            assert all(abs(a - b) < 1e-12 for a, b in zip(pT, course.softmax(LOGITS, T)))
    if course is not None:
        print("  ✓ every row matches course_examples.softmax(logits, temperature)")
    print("  worked example for T = 2:")
    half = apply_temperature(LOGITS, 2.0)
    exps = [math.exp(z) for z in half]
    print(f"    logits / 2  = {show(half, 2)}")
    print(f"    e^(z/2)     = {show(exps, 3)}   sum = {sum(exps):.3f}")
    print(f"    divided     = {show([e / sum(exps) for e in exps])}")
    print("  worked example for T = 0.5:")
    dbl = apply_temperature(LOGITS, 0.5)
    exps = [math.exp(z) for z in dbl]
    print(f"    logits / 0.5 = {show(dbl, 2)}")
    print(f"    e^(z/0.5)    = {show(exps, 2)}   sum = {sum(exps):.2f}")
    print(f"    divided      = {show([e / sum(exps) for e in exps])}")
    print("  as T -> 0 the distribution approaches greedy (all weight on the top token);")
    print("  as T grows it approaches uniform (1/5 = 0.200 each)")

    # ------------------------------------------------------------------ 5
    heading("5. Top-k sampling (k = 2): keep the k most probable tokens, renormalise, sample")
    k2 = top_k_filter(probs, 2)
    print(f"  original      {show(probs)}")
    print(f"  kept          {CANDIDATES[0]!r} {probs[0]:.3f} + {CANDIDATES[1]!r} {probs[1]:.3f} = {probs[0] + probs[1]:.3f}")
    print(f"  renormalised  {show(k2)}      ({probs[0]:.3f} / {probs[0] + probs[1]:.3f} = {k2[0]:.3f},  "
          f"{probs[1]:.3f} / {probs[0] + probs[1]:.3f} = {k2[1]:.3f})")
    assert abs(sum(k2) - 1) < 1e-12

    # ------------------------------------------------------------------ 6
    heading("6. Top-p (nucleus) sampling (p = 0.9): smallest set whose cumulative probability reaches p")
    print(f"  cumulative    {show(cum)}")
    p9 = top_p_filter(probs, 0.9)
    size = sum(1 for q in p9 if q > 0)
    print(f"  the nucleus is the first {size} tokens (cumulative {cum[size - 1]:.3f} >= 0.9; "
          f"the first {size - 1} only reach {cum[size - 2]:.3f})")
    print(f"  renormalised  {show(p9)}")
    assert abs(sum(p9) - 1) < 1e-12
    print("  the size of the nucleus adapts to how confident the model is (p = 0.9 every time):")
    for T, name in ((0.5, "confident (the T = 0.5 distribution)"), (1.0, "the original distribution"),
                    (2.0, "unsure (the T = 2 distribution)")):
        pT = softmax(apply_temperature(LOGITS, T))
        nuc = top_p_filter(pT, 0.9)
        n = sum(1 for q in nuc if q > 0)
        c2, a2 = [], 0.0
        for q in pT:
            a2 += q
            c2.append(a2)
        print(f"    {name:38s} {show(pT)}  cumulative {show(c2)}  ->  {n} tokens kept;  top-k (k = 2) always keeps 2")

    # ------------------------------------------------------------------ 7
    heading("7. Repetition penalty (1.2): divide positive logits by the penalty, multiply negative ones")
    pen = 1.2
    seen = {0}                                     # " mat" has already appeared in the text
    z_pen = repetition_penalty(LOGITS, seen, pen)
    p_pen = softmax(z_pen)
    print("  text so far: 'The cat sat on the mat. The dog sat on the'   ->  ' mat' has already appeared")
    print(f"  logits before {show(LOGITS, 2)}   probabilities {show(probs)}")
    print(f"  logits after  {show(z_pen, 3)}   probabilities {show(p_pen)}")
    print(f"    ' mat': {LOGITS[0]} / {pen} = {z_pen[0]:.3f}    probability {probs[0]:.3f} -> {p_pen[0]:.3f}")
    print(f"    ' floor': probability {probs[1]:.3f} -> {p_pen[1]:.3f}")
    z_neg = repetition_penalty(LOGITS, {4}, pen)
    print(f"  a negative logit is MULTIPLIED: ' moon' {LOGITS[4]} × {pen} = {z_neg[4]:.2f}"
          f"   (dividing would give {LOGITS[4] / pen:.2f}: higher, the wrong direction)")
    print(f"    probability of ' moon' {probs[4]:.4f} -> {softmax(z_neg)[4]:.4f}")

    # ------------------------------------------------------------------ 8
    heading("8. The generation loop, with a stop token and a maximum length   (toy lookup-table model)")
    prompt = ["The", " cat", " sat"]
    print("  greedy, from the prompt 'The cat sat':")
    new, why = generate(prompt, verbose=True)
    print(f"  generated {''.join(new)!r}  ({len(new)} tokens)   stopped by: {why}")
    print("  distributions used in the episode (step by step):")
    for last in (" sat", " on", " the", " mat", "."):
        cands, lg = TOY_MODEL[last]
        print(f"    after {last!r:7s}: " + "  ".join(f"{c!r} {p:.3f}" for c, p in zip(cands, softmax(lg))))
    print("  sampling at temperature 1 (seeds 1-5):")
    for seed in range(1, 6):
        new, why = generate(prompt, random.Random(seed), max_new_tokens=12)
        print(f"    seed {seed}: 'The cat sat{''.join(new)}'   [{why}, {len(new)} new tokens]")
    print("  sampling at temperature 0.5 (seeds 1-5):")
    for seed in range(1, 6):
        new, why = generate(prompt, random.Random(seed), temperature=0.5, max_new_tokens=12)
        print(f"    seed {seed}: 'The cat sat{''.join(new)}'   [{why}, {len(new)} new tokens]")
    print("  sampling at temperature 2 (seeds 1-5):")
    for seed in range(1, 6):
        new, why = generate(prompt, random.Random(seed), temperature=2.0, max_new_tokens=12)
        print(f"    seed {seed}: 'The cat sat{''.join(new)}'   [{why}, {len(new)} new tokens]")
    # greedy decoding can loop: a variant of the table in which ' and' is the top token after a noun
    loopy = dict(TOY_MODEL)
    for noun in CANDIDATES:
        loopy[noun] = ([" and", ".", " under", " on", " sat"], _NOUN_LOGITS)
    new, why = generate(prompt, max_new_tokens=14, table=loopy)
    print("  greedy on a variant of the table where ' and' is the top token after a noun:")
    print(f"    'The cat sat{''.join(new)}'   [{why}]")
    new, why = generate(prompt, max_new_tokens=14, table=loopy, penalty=1.6)
    print(f"    the same with a repetition penalty of 1.6: 'The cat sat{''.join(new)}'   [{why}]")
    try:
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        print(f"  GPT-2's real stop token: {enc.decode([enc.eot_token])!r} has id {enc.eot_token} "
              f"(vocabulary size {enc.n_vocab})")
    except Exception as ex:  # noqa: BLE001
        print(f"  (tiktoken not available: {ex})")

    # ------------------------------------------------------------------ 9
    heading("9. A chat template: the conversation becomes one sequence")
    messages = [{"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Where did the cat sit?"}]
    flat = chat_template(messages)
    print(flat)
    print("  (ChatML-style markers; other model families use different marker tokens)")

    # ----------------------------------------------------------------- 10
    heading("10. Context window: what the model can see")
    window = 8
    history = list(range(1, 13))                        # token positions 1..12 of a long conversation
    print(f"  context window = {window} tokens;  conversation so far = {len(history)} tokens: {history}")
    print(f"  one simple policy: keep the most recent {window}: {history[-window:]}   "
          f"(tokens {history[:-window]} are no longer visible)")
    print("  GPT-2 small: context window 1,024 tokens (it has 1,024 learned position vectors)")

    # ----------------------------------------------------------------- 11
    heading("11. The KV cache: same outputs, far less work")
    model = TinyStack()
    prompt_ids, n_new = [7, 3, 19, 42, 11], 59          # 5 prompt tokens + 59 generated = 64 tokens
    P, n = len(prompt_ids), len(prompt_ids) + n_new
    H, L = model.n_heads, model.n_layers
    print(f"  model: {L} layers, {H} heads, d_model {model.d_model}, random weights;  prompt {P} tokens, generate {n_new}")

    # (a) the keys and values of earlier tokens never change when a token is appended
    full = model.new_cache()
    model.forward(prompt_ids + [5, 9, 27], full)
    part = model.new_cache()
    model.forward(prompt_ids, part)
    drift = max(float((lf[m][:P] - lp[m]).abs().max()) for lf, lp in zip(full, part) for m in ("K", "V"))
    assert drift < 1e-9
    print(f"  ✓ in every layer, the keys and values of the first {P} tokens are the same whether or not "
          f"3 more tokens follow (largest difference {drift:.1e}: floating-point round-off)")

    model.reset_counters()
    t0 = time.perf_counter()
    ids_a, logits_a = generate_without_cache(model, prompt_ids, n_new)
    time_a = time.perf_counter() - t0
    count_a = (model.kv_rows, model.scores, model.token_passes)

    model.reset_counters()
    t0 = time.perf_counter()
    ids_b, logits_b = generate_with_cache(model, prompt_ids, n_new)
    time_b = time.perf_counter() - t0
    count_b = (model.kv_rows, model.scores, model.token_passes)

    assert ids_a == ids_b
    worst = max(float((a - b).abs().max()) for a, b in zip(logits_a, logits_b))
    assert worst < 1e-9
    print(f"  ✓ identical output: the same {n_new} token ids, largest difference between any two logits = {worst:.1e}")
    print(f"    generated ids (first 12): {ids_a[P:P + 12]}")

    # the final step of the uncached loop is not needed for the output above, but the cached loop also
    # runs one last decode step; to compare like with like we count what each loop actually computed.
    print(f"\n  {'':34s}{'no cache':>14s}{'KV cache':>14s}{'ratio':>9s}")
    for name, a, b in (("key vectors computed (= values)", count_a[0], count_b[0]),
                       ("attention scores computed", count_a[1], count_b[1]),
                       ("token positions pushed through a block", count_a[2], count_b[2])):
        print(f"  {name:38s}{a:>10,d}{b:>14,d}{a / b:>8.1f}×")
    # check the counters against the formulas
    lens = range(P, n)                                   # sequence length at each uncached step: 5 .. 63
    assert count_a[0] == L * sum(lens)
    assert count_a[1] == L * H * sum(t * t for t in lens)
    assert count_b[0] == L * n                           # every token's key is computed exactly once per layer
    assert count_b[1] == L * H * (P * P + sum(range(P + 1, n + 1)))
    print("  ✓ counters match the formulas: no cache  L·H·Σ t²   |   cache  L·H·(P² + Σ t)")
    print(f"  timing of this short run: no cache {time_a * 1000:.0f} ms, KV cache {time_b * 1000:.0f} ms "
          f"-> {time_a / time_b:.1f}× faster (at 64 tokens, fixed overheads still dominate)")

    # a longer sequence and a wider model, where the difference in work shows up on the clock
    big = TinyStack(d_model=128, n_layers=6, max_len=300, seed=1)
    t0 = time.perf_counter()
    ids_c, _ = generate_without_cache(big, prompt_ids, 295)
    time_c = time.perf_counter() - t0
    t0 = time.perf_counter()
    ids_d, _ = generate_with_cache(big, prompt_ids, 295)
    time_d = time.perf_counter() - t0
    assert ids_c == ids_d
    print(f"  timing, 6 layers, d_model 128, 300 tokens: no cache {time_c:.2f} s, KV cache {time_d:.2f} s "
          f"-> {time_c / time_d:.1f}× faster, same {len(ids_c)} tokens (timings vary from run to run and machine to machine)")

    print("\n  per step, for ONE head of ONE layer, with t tokens in the context:")
    for t in (4, 5, 6, 100, 1000):
        print(f"    t = {t:5d}:  no cache {t * t:>9,d} scores (t × t)     cache {t:>5,d} scores (1 × t)")
    print("  total for a sequence that grows from 1 to n tokens (one head of one layer):")
    for n_tok in (6, 100, 1000):
        no_cache = sum(t * t for t in range(1, n_tok + 1))
        cached = sum(range(1, n_tok + 1))
        print(f"    n = {n_tok:5d}:  no cache Σt² = {no_cache:>13,d} (~n³/3 = {n_tok ** 3 / 3:,.0f})   "
              f"cache Σt = {cached:>9,d} (~n²/2 = {n_tok ** 2 / 2:,.0f})   ratio {no_cache / cached:,.0f}×")

    print("\n  the price is memory: the cache stores 2 (K and V) × layers × tokens × d_model numbers")
    numbers = 2 * 12 * 1024 * 768
    print(f"    GPT-2 small, full context: 2 × 12 × 1,024 × 768 = {numbers:,d} numbers "
          f"= {numbers * 4 / 1e6:.1f} MB at 4 bytes each (32-bit floats)")
    print("    (768 = 12 heads × 64 numbers per head: the cache grows with context length, layers and heads)")
    hypo = 2 * 32 * 32_000 * 4096
    print(f"    a HYPOTHETICAL larger model (32 layers, d_model 4,096) holding 32,000 tokens: 2 × 32 × 32,000 × 4,096 = "
          f"{hypo:,d} numbers = {hypo * 2 / 1e9:.1f} GB at 2 bytes each (16-bit floats)")
    ours = 2 * L * n * model.d_model
    print(f"    our toy model after {n} tokens: 2 × {L} × {n} × {model.d_model} = {ours:,d} numbers")
    cache = model.new_cache()
    model.forward(ids_b[:n], cache)
    held = sum(c["K"].numel() + c["V"].numel() for c in cache)
    assert held == ours
    print("    ✓ which is exactly what the cache holds")

    # ----------------------------------------------------------------- 12
    heading("12. Numbers for the review questions and exercises")
    for T in (1.0, 2.0):
        print(f"  logits [2, 0] at T = {T}: {show(softmax(apply_temperature([2.0, 0.0], T)))}")
    ex = [0.5, 0.3, 0.15, 0.05]
    print(f"  distribution {ex}:")
    print(f"    top-k, k = 3      -> {show(top_k_filter(ex, 3))}")
    print(f"    top-p, p = 0.75   -> {show(top_p_filter(ex, 0.75))}")
    print(f"  repetition penalty 1.2 on a logit of 3.0: {3.0 / 1.2:.2f};  on a logit of -3.0: {-3.0 * 1.2:.2f}")
