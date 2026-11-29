"""
Episode 9 — Attention: the breakthrough idea.

Everything shown in the episode, computed step by step and then checked
against PyTorch's own implementation:

    1. scaled dot-product attention on the course's tiny example
       (3 tokens: the, cat, sat; d_k = 2), one operation at a time
    2. the same thing for ONE token with plain Python loops,
       so the dot products and the weighted sum are visible
    3. why we divide by sqrt(d_k): random vectors at d_k = 4, 64, 1024
    4. self-attention: Q, K and V computed from token vectors by three
       learned linear maps (nn.Linear), with every tensor shape printed
    5. the tiny example as self-attention: three hand-built matrices that
       turn three token vectors into exactly the Q, K and V of part 1

    Attention(Q, K, V) = softmax(Q Kᵀ / sqrt(d_k)) V

Run:  python python_demos/ep09_attention.py
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)   # avoid float32 round-off noise in printed values


def heading(title: str) -> None:
    print("\n" + "=" * 74 + f"\n{title}\n" + "=" * 74)


def fmt(t: torch.Tensor, digits: int = 3) -> str:
    """A 1-D tensor as a tidy list of rounded numbers (and never '-0.0')."""
    return "[" + ", ".join(f"{v + 0.0:.{digits}f}" for v in t.flatten().tolist()) + "]"


def show(name: str, m: torch.Tensor, digits: int = 3, labels: list[str] | None = None) -> None:
    """Print a matrix row by row, optionally with a token label in front of each row."""
    print(f"{name}   shape {tuple(m.shape)}")
    for i, row in enumerate(m):
        tag = f"{labels[i]:>5s}  " if labels else "       "
        print("   " + tag + fmt(row, digits))


# ----------------------------------------------------------------------------
# The course's tiny attention example (same numbers as course_examples.py)
# ----------------------------------------------------------------------------
TOKENS = ["the", "cat", "sat"]
# one ROW per token; hand-picked so the arithmetic can be done in your head
Q = torch.tensor([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])   # queries, shape (T, d_k) = (3, 2)
K = torch.tensor([[1.0, 1.0], [0.0, 2.0], [2.0, 0.0]])   # keys,    shape (T, d_k) = (3, 2)
V = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])   # values,  shape (T, d_v) = (3, 2)


# ----------------------------------------------------------------------------
# The whole mechanism as one function (this is the code shown in the episode)
# ----------------------------------------------------------------------------
def attention(Q, K, V):
    d_k = Q.shape[-1]                        # size of a key
    scores = Q @ K.T                         # each query · each key
    scaled = scores / math.sqrt(d_k)         # keep them small
    weights = torch.softmax(scaled, dim=-1)  # rows sum to 1
    out = weights @ V                        # blend the values
    return out, weights


class SelfAttention(nn.Module):
    """Self-attention: Q, K and V all come from the same token vectors.
    W_Q — what am I looking for?  W_K — what do I offer?  W_V — what do I hand over?"""

    def __init__(self, d_model, d_k, d_v):
        super().__init__()
        self.W_Q = nn.Linear(d_model, d_k, bias=False)
        self.W_K = nn.Linear(d_model, d_k, bias=False)
        self.W_V = nn.Linear(d_model, d_v, bias=False)

    def forward(self, x):          # x: (T, d_model)
        Q = self.W_Q(x)            # (T, d_k)
        K = self.W_K(x)            # (T, d_k)
        V = self.W_V(x)            # (T, d_v)
        return attention(Q, K, V)


# ----------------------------------------------------------------------------
def part1_step_by_step() -> dict:
    heading("1. Scaled dot-product attention, one operation at a time")
    T, d_k = Q.shape
    print(f"tokens = {TOKENS}     T = {T} tokens,  d_k = {d_k}")
    show("\nQ (queries)", Q, 0, TOKENS)
    show("K (keys)", K, 0, TOKENS)
    show("V (values)", V, 0, TOKENS)

    # Step 1 — scores: the dot product of every query with every key.
    # K.T swaps rows and columns, so that the ROWS of Q meet the ROWS of K.
    scores = Q @ K.T
    show("\nstep 1  scores = Q Kᵀ", scores, 0, TOKENS)

    # Step 2 — scale by the square root of the key dimension.
    scaled = scores / math.sqrt(d_k)
    print(f"\nsqrt(d_k) = sqrt({d_k}) = {math.sqrt(d_k):.3f}")
    show("step 2  scaled = scores / sqrt(d_k)", scaled, 3, TOKENS)

    # Step 3 — softmax along each row turns scores into attention weights.
    exps = torch.exp(scaled)
    weights = exps / exps.sum(dim=-1, keepdim=True)
    show("\n        e^scaled", exps, 3, TOKENS)
    print("        row totals       " + fmt(exps.sum(dim=-1)))
    show("step 3  weights = softmax(scaled)   (each row sums to 1)", weights, 3, TOKENS)
    print("        row sums         " + fmt(weights.sum(dim=-1)))

    # Step 4 — each token's output is the weighted sum of all value vectors.
    out = weights @ V
    show("\nstep 4  output = weights V", out, 3, TOKENS)

    # --- checks ---------------------------------------------------------
    assert torch.equal(scores, torch.tensor([[1.0, 0, 2], [2, 4, 0], [2, 2, 2]]))
    assert torch.allclose(weights, torch.softmax(scaled, dim=-1))
    assert torch.allclose(weights.sum(dim=-1), torch.ones(T))
    # our function gives the same answer ...
    out_fn, weights_fn = attention(Q, K, V)
    assert torch.allclose(out, out_fn) and torch.allclose(weights, weights_fn)
    # ... and so does PyTorch's built-in implementation
    builtin = F.scaled_dot_product_attention(Q, K, V)
    assert torch.allclose(out, builtin)
    # ... and the course's single source of truth
    try:
        from course_examples import attention as canonical
        ref = canonical()
        assert torch.allclose(weights, ref["weights"]) and torch.allclose(out, ref["out"])
        print("\nmatches course_examples.attention()                       ✓")
    except ImportError:
        pass
    print("matches torch.nn.functional.scaled_dot_product_attention  ✓")
    show("F.scaled_dot_product_attention(Q, K, V)", builtin, 3, TOKENS)
    return {"scores": scores, "scaled": scaled, "exps": exps, "weights": weights, "out": out}


# ----------------------------------------------------------------------------
def part2_one_token_with_loops(expected: dict) -> None:
    heading('2. One token ("the") with plain Python loops')
    q_rows, k_rows, v_rows = Q.tolist(), K.tolist(), V.tolist()
    i = 0                                   # the token doing the looking: "the"
    q = q_rows[i]
    d_k = len(q)
    print(f'query of "{TOKENS[i]}": q = {q}')

    # 1) a dot product with every key: multiply matching entries, add
    scores = []
    for j, k in enumerate(k_rows):
        terms = [q[n] * k[n] for n in range(d_k)]
        s = sum(terms)
        scores.append(s)
        written = " + ".join(f"{q[n]:g}·{k[n]:g}" for n in range(d_k))
        print(f'  q · k_{TOKENS[j]:<3s} = {written} = {s:g}')

    # 2) divide by sqrt(d_k)
    scaled = [s / math.sqrt(d_k) for s in scores]
    print("  scaled scores:", [round(s, 3) for s in scaled])

    # 3) softmax: e to each score, divided by the total
    exps = [math.exp(s) for s in scaled]
    total = sum(exps)
    weights = [e / total for e in exps]
    print("  e^score      :", [round(e, 3) for e in exps], f"  total = {total:.3f}")
    print("  weights      :", [round(w, 3) for w in weights], f"  sum = {sum(weights):.3f}")

    # 4) weighted sum of the value vectors
    d_v = len(v_rows[0])
    out = [0.0] * d_v
    pieces = []
    for j, v in enumerate(v_rows):
        for n in range(d_v):
            out[n] += weights[j] * v[n]
        pieces.append(f"{weights[j]:.3f}·{[int(a) for a in v]}")
    print("  output       = " + " + ".join(pieces))
    for n in range(d_v):
        written = " + ".join(f"{weights[j]:.3f}·{v_rows[j][n]:g}" for j in range(len(v_rows)))
        print(f"    entry {n + 1}    = {written} = {out[n]:.3f}")
    print("               =", [round(o, 3) for o in out])

    assert torch.allclose(torch.tensor(weights), expected["weights"][i])
    assert torch.allclose(torch.tensor(out), expected["out"][i])
    print("  same as row 0 of the matrix version  ✓")


# ----------------------------------------------------------------------------
def part3_why_scale() -> None:
    heading("3. Why divide by sqrt(d_k)?")
    print("Queries and keys with independent random entries (mean 0, variance 1).")
    print("A dot product is a sum of d_k terms, so its spread (standard deviation)")
    print("grows like sqrt(d_k). Dividing by sqrt(d_k) brings it back to about 1.\n")

    g = torch.Generator().manual_seed(9)
    n_trials, n_keys = 20_000, 8            # each trial: 1 query against 8 keys
    print(f"{n_trials:,} trials, each one query against {n_keys} keys\n")
    print(f"{'d_k':>6s} {'sqrt':>6s} | {'std raw':>8s} {'std scaled':>10s} | "
          f"{'top weight raw':>14s} {'scaled':>7s} | {'softmax gradient raw':>20s} {'scaled':>7s}")
    examples = {}
    for d_k in (4, 64, 1024):
        q = torch.randn(n_trials, 1, d_k, generator=g)
        k = torch.randn(n_trials, n_keys, d_k, generator=g)
        raw = (q * k).sum(dim=-1)                    # (n_trials, n_keys) dot products
        scaled = raw / math.sqrt(d_k)
        w_raw, w_scaled = torch.softmax(raw, dim=-1), torch.softmax(scaled, dim=-1)

        # How much does the softmax output move when a score changes?
        # Its derivative matrix is diag(w) − w wᵀ; we report its average size.
        def grad_size(w: torch.Tensor) -> float:
            jac = torch.diag_embed(w) - w.unsqueeze(-1) * w.unsqueeze(-2)
            return jac.norm(dim=(-2, -1)).mean().item()

        print(f"{d_k:6d} {math.sqrt(d_k):6.1f} | {raw.std().item():8.2f} {scaled.std().item():10.2f} | "
              f"{w_raw.max(dim=-1).values.mean().item():14.3f} {w_scaled.max(dim=-1).values.mean().item():7.3f} | "
              f"{grad_size(w_raw):20.4f} {grad_size(w_scaled):7.4f}")
        examples[d_k] = (raw[0], w_raw[0], scaled[0], w_scaled[0])

    print("\n'top weight' = the largest attention weight, averaged over the trials")
    print("               (1.0 would mean all attention on a single token)")
    print("'softmax gradient' = average size of d(weights)/d(scores); near 0 means")
    print("               the scores can change and the weights barely respond\n")

    # softmax works with e^score, so a gap between two scores becomes a RATIO of weights
    print(f"a gap of 10 between two scores → a ratio of e^10 = {math.exp(10):,.0f} to 1 between their weights\n")

    for d_k, (raw, w_raw, scaled, w_scaled) in examples.items():
        print(f"one example at d_k = {d_k}:")
        print(f"   raw scores      {fmt(raw, 1)}")
        print(f"   softmax(raw)    {fmt(w_raw, 3)}")
        print(f"   scaled scores   {fmt(scaled, 2)}")
        print(f"   softmax(scaled) {fmt(w_scaled, 3)}")


# ----------------------------------------------------------------------------
def part4_self_attention() -> None:
    heading("4. Self-attention: Q, K, V from three learned linear maps")
    torch.manual_seed(0)
    T, d_model, d_k, d_v = 5, 8, 4, 4
    x = torch.randn(T, d_model)             # stand-in for 5 token embeddings (+ positions)
    layer = SelfAttention(d_model, d_k, d_v)

    print(f"T = {T} tokens,  d_model = {d_model},  d_k = {d_k},  d_v = {d_v}\n")
    print(f"x                      {tuple(x.shape)}   token vectors, one row per token")
    # nn.Linear stores its weight as (outputs, inputs) — the W of z = Wx from Episode 4.
    print(f"W_Q                    {tuple(layer.W_Q.weight.shape)}   learnable")
    print(f"W_K                    {tuple(layer.W_K.weight.shape)}   learnable")
    print(f"W_V                    {tuple(layer.W_V.weight.shape)}   learnable")
    Qx, Kx, Vx = layer.W_Q(x), layer.W_K(x), layer.W_V(x)
    print(f"Q = W_Q applied to x   {tuple(Qx.shape)}")
    print(f"K = W_K applied to x   {tuple(Kx.shape)}")
    print(f"V = W_V applied to x   {tuple(Vx.shape)}")
    scores = Qx @ Kx.T
    print(f"scores = Q Kᵀ          {tuple(scores.shape)}   one score per (query token, key token) pair")
    out, weights = layer(x)
    print(f"weights                {tuple(weights.shape)}   rows sum to {fmt(weights.sum(dim=-1), 2)}")
    print(f"output                 {tuple(out.shape)}   one new vector per token")

    # each row of Q really is  q = W_Q x  for that token (the Wx of Episode 4)
    assert torch.allclose(Qx[2], layer.W_Q.weight @ x[2])
    assert torch.allclose(out, F.scaled_dot_product_attention(Qx, Kx, Vx))
    n_params = sum(p.numel() for p in layer.parameters())
    print(f"\nlearnable parameters: 3 matrices = {n_params} numbers "
          f"({d_k}×{d_model} + {d_k}×{d_model} + {d_v}×{d_model})")
    show("\nattention weights (random, untrained matrices — no meaningful pattern yet)", weights.detach(), 2)

    # For scale: GPT-2 small has d_model = 768, and (across its 12 heads) its query, key and
    # value matrices are each 768 × 768 — in every one of its 12 layers.
    gpt2 = 3 * 768 * 768
    print(f"GPT-2 small, one layer: W_Q, W_K, W_V together = 3 × 768 × 768 = {gpt2:,} weights "
          f"(≈ {gpt2 / 1e6:.1f} million), in each of 12 layers")

    # The matrices are ordinary weights: a loss on the output sends gradients back to them.
    loss = out.pow(2).mean()                # any loss will do for the demonstration
    loss.backward()
    print(f"\nafter loss.backward():  W_Q.grad {tuple(layer.W_Q.weight.grad.shape)}, "
          f"W_K.grad {tuple(layer.W_K.weight.grad.shape)}, W_V.grad {tuple(layer.W_V.weight.grad.shape)}")
    print("→ W_Q, W_K and W_V are trained by backpropagation like every other weight.")


# ----------------------------------------------------------------------------
# 5. Where the tiny example's Q, K, V could come from.
#    Three token vectors (d_model = 3) and three hand-built matrices such that
#    q = W_Q x,  k = W_K x,  v = W_V x  give exactly the rows used in part 1.
# ----------------------------------------------------------------------------
X_TINY = torch.tensor([[1.0, 0.0, 0.0],     # x_the
                       [1.0, 1.0, 0.0],     # x_cat
                       [0.0, 1.0, 1.0]])    # x_sat
W_Q_TINY = torch.tensor([[1.0, -1.0, 2.0], [0.0, 2.0, -1.0]])   # shape (d_k, d_model) = (2, 3)
W_K_TINY = torch.tensor([[1.0, -1.0, 3.0], [1.0, 1.0, -1.0]])   # shape (d_k, d_model) = (2, 3)
W_V_TINY = torch.tensor([[1.0, -1.0, 2.0], [0.0, 1.0, 0.0]])    # shape (d_v, d_model) = (2, 3)


def part5_tiny_example_as_self_attention() -> None:
    heading("5. The tiny example as self-attention (hand-built matrices)")
    show("token vectors x (one row per token)", X_TINY, 0, TOKENS)
    show("W_Q", W_Q_TINY, 0)
    show("W_K", W_K_TINY, 0)
    show("W_V", W_V_TINY, 0)
    print()
    for i, tok in enumerate(TOKENS):
        x = X_TINY[i]
        q, k, v = W_Q_TINY @ x, W_K_TINY @ x, W_V_TINY @ x        # the Wx of Episode 4
        print(f"  {tok}:  x = {fmt(x, 0)}   q = W_Q x = {fmt(q, 0)}   k = W_K x = {fmt(k, 0)}   v = W_V x = {fmt(v, 0)}")
        assert torch.equal(q, Q[i]) and torch.equal(k, K[i]) and torch.equal(v, V[i])
    # all tokens at once: one row per token, so the matrices appear transposed
    assert torch.equal(X_TINY @ W_Q_TINY.T, Q)
    assert torch.equal(X_TINY @ W_K_TINY.T, K)
    assert torch.equal(X_TINY @ W_V_TINY.T, V)
    print("\n  stacked row by row these are exactly Q, K and V from part 1  ✓")


if __name__ == "__main__":
    results = part1_step_by_step()
    part2_one_token_with_loops(results)
    part3_why_scale()
    part4_self_attention()
    part5_tiny_example_as_self_attention()
