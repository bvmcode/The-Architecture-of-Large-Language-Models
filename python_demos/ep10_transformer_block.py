"""
Episode 10 — Multi-head attention and the transformer block.

Everything shown in the episode, computed step by step and checked against
PyTorch's own implementations:

    1. causal masking on the course's tiny attention example
       (3 tokens: the, cat, sat; d_k = 2)
    2. multi-head causal self-attention written out one operation at a time
       (split into heads, attend, concatenate, project), every shape printed
    3. twelve heads cost the same number of parameters as one big head
    4. residual connections: x + f(x), and what they do for gradients
    5. layer normalization by hand, compared with nn.LayerNorm
    6. the position-wise feed-forward network, and GELU
    7. one complete pre-norm transformer block at GPT-2 small sizes,
       with the shape of every major tensor
    8. the parameter count of that block, component by component

    x = x + Attention(LN(x))
    x = x + FFN(LN(x))

From this episode on, tensors are written the way PyTorch stores them:
shape (B, T, d_model) = (batch size, sequence length in tokens, vector width).

Run:  python python_demos/ep10_transformer_block.py
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)   # avoid float32 round-off noise in printed values

# GPT-2 small, the course's reference model for tensor shapes
D_MODEL = 768      # width of every token vector
N_HEADS = 12       # attention heads per block
N_LAYERS = 12      # blocks in the stack


def heading(title: str) -> None:
    print("\n" + "=" * 74 + f"\n{title}\n" + "=" * 74)


def fmt(t: torch.Tensor, digits: int = 3) -> str:
    """A 1-D tensor as a tidy list of rounded numbers (and never '-0.0')."""
    def one(v: float) -> str:
        if v == float("-inf"):
            return "-inf"
        return f"{v + 0.0:.{digits}f}"
    return "[" + ", ".join(one(v) for v in t.flatten().tolist()) + "]"


def show(name: str, m: torch.Tensor, digits: int = 3, labels: list[str] | None = None) -> None:
    """Print a matrix row by row, optionally with a token label in front of each row."""
    print(f"{name}   shape {tuple(m.shape)}")
    for i, row in enumerate(m):
        tag = f"{labels[i]:>5s}  " if labels else "       "
        print("   " + tag + fmt(row, digits))


def shape(name: str, t: torch.Tensor) -> None:
    print(f"   {name:<44s} {str(tuple(t.shape)):<18s}")


def n_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


# ----------------------------------------------------------------------------
# The course's tiny attention example (same numbers as course_examples.py)
# ----------------------------------------------------------------------------
TOKENS = ["the", "cat", "sat"]
Q = torch.tensor([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])   # queries, one row per token
K = torch.tensor([[1.0, 1.0], [0.0, 2.0], [2.0, 0.0]])   # keys
V = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])   # values


def causal_attention(Q, K, V):
    """Scaled dot-product attention in which no token can see a later token."""
    T, d_k = Q.shape
    scores = Q @ K.T / math.sqrt(d_k)                  # (T, T) scaled scores
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))   # hide the future
    weights = torch.softmax(scores, dim=-1)            # e^(-inf) = 0
    return weights @ V, weights, scores


# ----------------------------------------------------------------------------
# The pieces of a transformer block (this is the code shown in the episode)
# ----------------------------------------------------------------------------
class MultiHeadAttention(nn.Module):
    """Causal multi-head self-attention: split, attend, concatenate, project."""

    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads           # 768 / 12 = 64
        self.W_Q = nn.Linear(d_model, d_model)     # the query maps of all heads, stacked
        self.W_K = nn.Linear(d_model, d_model)     # ... and the key maps
        self.W_V = nn.Linear(d_model, d_model)     # ... and the value maps
        self.W_O = nn.Linear(d_model, d_model)     # output projection

    def split(self, t):                            # (B, T, d_model) -> (B, h, T, d_head)
        B, T, _ = t.shape
        return t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

    def forward(self, x):                          # x: (B, T, d_model)
        B, T, d_model = x.shape
        Q = self.split(self.W_Q(x))                # (B, h, T, d_head)
        K = self.split(self.W_K(x))                # (B, h, T, d_head)
        V = self.split(self.W_V(x))                # (B, h, T, d_head)
        scores = Q @ K.transpose(-2, -1) / math.sqrt(self.d_head)   # (B, h, T, T)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))            # hide the future
        weights = torch.softmax(scores, dim=-1)    # (B, h, T, T)
        heads = weights @ V                        # (B, h, T, d_head)
        concat = heads.transpose(1, 2).reshape(B, T, d_model)       # (B, T, d_model)
        return self.W_O(concat)                    # (B, T, d_model)


class FeedForward(nn.Module):
    """Position-wise feed-forward network: FFN(x) = W2 · GELU(W1 x + b1) + b2."""

    def __init__(self, d_model):
        super().__init__()
        self.W1 = nn.Linear(d_model, 4 * d_model)   # expand:   768 -> 3,072
        self.W2 = nn.Linear(4 * d_model, d_model)   # contract: 3,072 -> 768

    def forward(self, x):                           # x: (B, T, d_model)
        return self.W2(F.gelu(self.W1(x)))


class Block(nn.Module):
    """One pre-norm transformer block, the arrangement used by GPT-2."""

    def __init__(self, d_model, n_heads):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model)

    def forward(self, x):                  # x: (B, T, d_model)
        x = x + self.attn(self.ln1(x))     # between tokens
        x = x + self.ffn(self.ln2(x))      # each token on its own
        return x


def layer_norm_by_hand(x, gamma, beta, eps=1e-5):
    """LN(x) = gamma * (x - mean) / std + beta, over the LAST dimension (one token's vector)."""
    mu = x.mean(dim=-1, keepdim=True)                           # the mean of the vector
    var = ((x - mu) ** 2).mean(dim=-1, keepdim=True)            # average squared distance from the mean
    sigma = torch.sqrt(var + eps)                               # standard deviation (eps avoids dividing by 0)
    return gamma * (x - mu) / sigma + beta


# ----------------------------------------------------------------------------
def part1_causal_mask() -> dict:
    heading("1. Causal masking on the tiny attention example")
    T, d_k = Q.shape
    print(f"tokens = {TOKENS}     T = {T},  d_k = {d_k}")

    scaled = Q @ K.T / math.sqrt(d_k)
    show("\nscaled scores  Q Kᵀ / sqrt(d_k)   (Episode 9)", scaled, 3, TOKENS)

    # The mask: True wherever the column (the token looked AT) comes after the row (the token LOOKING).
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    print("\nmask (True = a later token, must be hidden)")
    for i, row in enumerate(mask.tolist()):
        print(f"   {TOKENS[i]:>5s}  {row}")

    masked = scaled.masked_fill(mask, float("-inf"))
    show("\nmasked scores  (future positions set to -inf)", masked, 3, TOKENS)

    exps = torch.exp(masked)                       # e^(-inf) is exactly 0
    show("\ne^score   (e^(-inf) = 0)", exps, 3, TOKENS)
    print("   row totals    " + fmt(exps.sum(dim=-1)))
    weights = exps / exps.sum(dim=-1, keepdim=True)
    show("\nattention weights = softmax(masked scores)", weights, 3, TOKENS)
    print("   row sums      " + fmt(weights.sum(dim=-1)))
    out = weights @ V
    show("\noutput = weights V", out, 3, TOKENS)

    without = torch.softmax(scaled, dim=-1)
    show("\nfor comparison, the weights WITHOUT the mask (Episode 9)", without, 3, TOKENS)

    # --- checks ---------------------------------------------------------
    out_fn, weights_fn, masked_fn = causal_attention(Q, K, V)
    assert torch.allclose(out, out_fn) and torch.allclose(weights, weights_fn) and torch.equal(masked, masked_fn)
    assert torch.equal(weights[mask], torch.zeros(3))               # exactly zero above the diagonal
    assert torch.allclose(weights.sum(dim=-1), torch.ones(T))       # and every row still sums to 1
    assert torch.allclose(weights, torch.tensor([[1, 0, 0], [0.196, 0.804, 0], [1 / 3, 1 / 3, 1 / 3]]), atol=5e-4)
    assert torch.allclose(out, torch.tensor([[1, 0], [0.196, 0.804], [2 / 3, 2 / 3]]), atol=5e-4)
    builtin = F.scaled_dot_product_attention(Q[None], K[None], V[None], is_causal=True)[0]
    assert torch.allclose(out, builtin)
    print("\nmatches F.scaled_dot_product_attention(..., is_causal=True)   ✓")
    try:
        from course_examples import attention as canonical
        ref = canonical(causal=True)
        assert torch.equal(masked, ref["scaled"])
        assert torch.allclose(weights, ref["weights"]) and torch.allclose(out, ref["out"])
        print("matches course_examples.attention(causal=True)                ✓")
    except ImportError:
        pass
    return {"masked": masked, "exps": exps, "weights": weights, "out": out}


def part2_multi_head() -> None:
    heading("2. Multi-head causal self-attention, one operation at a time")
    torch.manual_seed(0)
    B, T, d_model, h = 2, 5, D_MODEL, N_HEADS
    d_head = d_model // h
    mha = MultiHeadAttention(d_model, h)
    x = torch.randn(B, T, d_model)
    print(f"B = {B} sequences,  T = {T} tokens,  d_model = {d_model},  h = {h} heads,  d_head = {d_model} / {h} = {d_head}\n")
    shape("x  (one vector per token)", x)

    # project: three linear maps of the same token vectors
    q, k, v = mha.W_Q(x), mha.W_K(x), mha.W_V(x)
    shape("W_Q x   (queries of all heads, side by side)", q)
    # split: cut the 768 numbers into 12 groups of 64, and move the head axis forward
    q4 = q.view(B, T, h, d_head)
    shape("  .view(B, T, h, d_head)", q4)
    Qh, Kh, Vh = q4.transpose(1, 2), mha.split(k), mha.split(v)
    shape("  .transpose(1, 2)  ->  Q, split into heads", Qh)
    shape("K, split into heads", Kh)
    shape("V, split into heads", Vh)
    # attend: scaled dot-product attention, in every head independently
    scores = Qh @ Kh.transpose(-2, -1) / math.sqrt(d_head)
    shape("scores = Q Kᵀ / sqrt(d_head)", scores)
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    shape("weights = softmax(masked scores)", weights)
    heads = weights @ Vh
    shape("head outputs = weights V", heads)
    # concatenate: put the 12 pieces of 64 back side by side
    concat = heads.transpose(1, 2).reshape(B, T, d_model)
    shape("concatenated", concat)
    # project: one more linear map mixes the heads' results
    out = mha.W_O(concat)
    shape("W_O · concatenated   (output projection)", out)

    # --- checks ---------------------------------------------------------
    assert torch.allclose(out, mha(x))
    # every head is plain scaled dot-product attention with a causal mask
    builtin = F.scaled_dot_product_attention(Qh, Kh, Vh, is_causal=True)
    assert torch.allclose(heads, builtin)
    print("\nstep-by-step result equals MultiHeadAttention.forward(x)              ✓")
    print("each head equals F.scaled_dot_product_attention(..., is_causal=True)  ✓")
    assert torch.allclose(weights.sum(dim=-1), torch.ones(B, h, T))
    assert torch.equal(weights[..., mask], torch.zeros(B, h, 10))
    print("every row of every head sums to 1; all weights on later tokens are 0  ✓")

    # one head, one sequence: what a single attention matrix looks like (random weights!)
    show("\nhead 0 of sequence 0 (an untrained model, so the pattern means nothing yet)", weights[0, 0], 3)

    # the same heads, seen as 12 separate small matrices: head i owns rows 64*i .. 64*i + 63 of W_Q
    i = 3
    Wq_i = mha.W_Q.weight[i * d_head:(i + 1) * d_head]             # (64, 768)
    bq_i = mha.W_Q.bias[i * d_head:(i + 1) * d_head]
    assert torch.allclose(x @ Wq_i.T + bq_i, Qh[:, i])
    print(f"\nhead {i}'s own query matrix = rows {i * d_head}..{(i + 1) * d_head - 1} of W_Q, shape {tuple(Wq_i.shape)}:"
          f"  768 numbers in, 64 out  ✓")

    # causality: changing the LAST token cannot change the output at any earlier position
    x2 = x.clone()
    x2[:, -1] = torch.randn(B, d_model)
    out2 = mha(x2)
    assert torch.allclose(out[:, :-1], out2[:, :-1]) and not torch.allclose(out[:, -1], out2[:, -1])
    print("replace the last token: outputs at positions 0..3 are unchanged, position 4 changes  ✓")


def part3_same_cost() -> None:
    heading("3. Twelve small heads cost the same as one big head")
    d, h = D_MODEL, N_HEADS
    d_head = d // h
    one_big = d * d                      # one head with d_k = 768: a 768 × 768 matrix
    per_head = d_head * d                # one head with d_k = 64:  a 64 × 768 matrix
    print(f"one head of size {d}:      W_Q is {d} × {d}                = {one_big:,} weights")
    print(f"one head of size {d_head}:       W_Q is {d_head} × {d}                 = {per_head:,} weights")
    print(f"{h} heads of size {d_head}:       {h} × {per_head:,}                     = {h * per_head:,} weights")
    assert h * per_head == one_big
    print(f"\nW_Q + W_K + W_V:           3 × {one_big:,}                 = {3 * one_big:,} weights")
    print(f"output projection W_O:     {d} × {d}                     = {one_big:,} weights")
    print(f"biases:                    4 × {d}                       = {4 * d:,}")
    total = 4 * one_big + 4 * d
    print(f"multi-head attention, total                              = {total:,} parameters")
    assert total == n_params(MultiHeadAttention(d, h)) == 2_362_368


def part4_residual() -> None:
    heading("4. Residual connections: x + f(x)")
    x = torch.tensor([2.0, -1.0, 0.5, 3.0])          # a token's vector (illustrative)
    fx = torch.tensor([0.3, 0.2, -0.4, 0.1])         # what a layer computed from it (illustrative)
    print("a token's vector          x        = " + fmt(x, 1))
    print("the layer's correction    f(x)     = " + fmt(fx, 1))
    print("what is passed on         x + f(x) = " + fmt(x + fx, 1))

    print("\nwhy it helps gradients: the slope of x + f(x) with respect to x is 1 + f'(x)")
    slope = 0.25                                     # the largest slope a sigmoid can have (Episode 7)
    print(f"   12 layers WITHOUT a skip, each with slope {slope}:  {slope}^12 = {slope ** 12:.10f}")
    print(f"   Episode 7's ten layers:                           {slope}^10 = {slope ** 10:.8f}")
    print("   with a skip, the factor per layer is 1 + f'(x): the '1' is a path the gradient")
    print("   travels unchanged, however small f'(x) becomes")

    # measured: the same 12 sigmoid layers, without and with residual connections
    torch.manual_seed(0)
    depth, width = 12, 64
    layers = [nn.Linear(width, width) for _ in range(depth)]
    x0 = torch.randn(8, width)

    def first_layer_gradient(residual: bool) -> float:
        for layer in layers:
            layer.zero_grad()
        hid = x0
        for layer in layers:
            f = torch.sigmoid(layer(hid))
            hid = hid + f if residual else f
        hid.pow(2).mean().backward()
        return layers[0].weight.grad.norm().item()

    plain, skip = first_layer_gradient(False), first_layer_gradient(True)
    print(f"\nmeasured on a toy stack of {depth} sigmoid layers of width {width} (same weights both times):")
    print(f"   size of the gradient reaching layer 1, plain stack      {plain:.2e}")
    print(f"   size of the gradient reaching layer 1, with x + f(x)    {skip:.2e}")
    print(f"   ratio                                                   {skip / plain:,.0f} ×")
    assert skip > 1000 * plain


def part5_layer_norm() -> None:
    heading("5. Layer normalization by hand, and with nn.LayerNorm")
    x = torch.tensor([1.0, 7.0, 9.0, 15.0])          # one token's vector (d_model = 4 here)
    mu = x.mean()
    dev = x - mu
    var = (dev ** 2).mean()
    sigma = var.sqrt()
    print("x                          = " + fmt(x, 0))
    print(f"mean  mu                   = ({' + '.join(str(int(v)) for v in x.tolist())}) / 4 = {mu:.0f}")
    print("x - mu                     = " + fmt(dev, 0))
    print("(x - mu)^2                 = " + fmt(dev ** 2, 0))
    print(f"variance = their mean      = {var:.0f}")
    print(f"standard deviation  sigma  = sqrt({var:.0f}) = {sigma:.0f}")
    z = dev / sigma
    print("(x - mu) / sigma           = " + fmt(z, 1))
    print(f"   its mean is {z.mean() + 0.0:.1f} and its standard deviation is {z.std(unbiased=False):.1f}")

    ln = nn.LayerNorm(4)                             # gamma starts at 1, beta at 0
    print("\nnn.LayerNorm(4)(x)         = " + fmt(ln(x).detach(), 4))
    assert torch.allclose(ln(x), z, atol=1e-5)
    assert torch.allclose(ln(x), layer_norm_by_hand(x, ln.weight, ln.bias))
    print("by hand = nn.LayerNorm     ✓   (PyTorch adds eps = 1e-5 under the square root)")
    print(f"learned parameters: gamma {tuple(ln.weight.shape)} starts at {fmt(ln.weight.detach(), 0)}, "
          f"beta {tuple(ln.bias.shape)} starts at {fmt(ln.bias.detach(), 0)}")

    # gamma and beta let the model choose another scale and centre, per dimension
    gamma = torch.tensor([2.0, 2.0, 2.0, 2.0])
    beta = torch.tensor([0.5, 0.5, 0.5, 0.5])
    with torch.no_grad():
        ln.weight.copy_(gamma)
        ln.bias.copy_(beta)
    print("\nwith gamma = 2, beta = 0.5:  2 · " + fmt(z, 1) + " + 0.5 = " + fmt(ln(x).detach(), 1))
    assert torch.allclose(ln(x), layer_norm_by_hand(x, gamma, beta))

    # whatever the scale of the input, the output lands in the same range
    big = 100 * x
    print("\na vector 100 times larger:   " + fmt(big, 0) + "  ->  " + fmt(layer_norm_by_hand(big, 1.0, 0.0), 1))
    assert torch.allclose(layer_norm_by_hand(big, 1.0, 0.0), z, atol=1e-5)

    # on a (B, T, d_model) tensor every token's vector is normalized separately
    torch.manual_seed(0)
    xb = torch.randn(2, 5, D_MODEL) * 7 + 3
    ln768 = nn.LayerNorm(D_MODEL)
    y = ln768(xb)
    assert torch.allclose(y, layer_norm_by_hand(xb, ln768.weight, ln768.bias))
    print(f"\non a tensor of shape {tuple(xb.shape)}: output shape {tuple(y.shape)}")
    print(f"   means of the 10 token vectors, before: {xb.mean(-1).min():.2f} … {xb.mean(-1).max():.2f}"
          f"    after: {y.mean(-1).abs().max() + 0.0:.2f}")
    print(f"   standard deviations,          before: {xb.std(-1).min():.2f} … {xb.std(-1).max():.2f}"
          f"    after: {y.std(-1, unbiased=False).mean():.2f}")
    print(f"   parameters of nn.LayerNorm({D_MODEL}): gamma {D_MODEL} + beta {D_MODEL} = {n_params(ln768):,}")


def part6_feed_forward() -> None:
    heading("6. The position-wise feed-forward network")
    torch.manual_seed(0)
    ffn = FeedForward(D_MODEL)
    x = torch.randn(2, 5, D_MODEL)
    hidden = ffn.W1(x)
    shape("x", x)
    shape("W1 x + b1   (expand to 4 × d_model)", hidden)
    shape("GELU(...)", F.gelu(hidden))
    out = ffn.W2(F.gelu(hidden))
    shape("W2 · GELU(...) + b2   (back to d_model)", out)
    assert torch.allclose(out, ffn(x))

    # "position-wise": every token goes through the SAME network, alone
    alone = ffn(x[0, 3])                             # one token's vector, by itself
    assert torch.allclose(alone, out[0, 3])
    print("\nFFN(one token alone) equals that token's row of FFN(whole sequence)   ✓")
    x2 = x.clone()
    x2[0, 0] = torch.randn(D_MODEL)                  # change a DIFFERENT token ...
    assert torch.allclose(ffn(x2)[0, 3], out[0, 3])  # ... and token 3's result does not move
    print("changing another token leaves this token's FFN output unchanged       ✓")

    print("\nactivation functions (z = -3 … 3)")
    z = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0])
    print("   z        " + fmt(z, 0))
    print("   ReLU     " + fmt(F.relu(z), 3) + "    max(0, z) — the 2017 transformer")
    print("   GELU     " + fmt(F.gelu(z), 3) + "    z · Phi(z)  — GPT-2")
    print("   SiLU     " + fmt(F.silu(z), 3) + "    z · sigmoid(z) — the 'Swi' in SwiGLU")

    w1, b1 = D_MODEL * 4 * D_MODEL, 4 * D_MODEL
    w2, b2 = 4 * D_MODEL * D_MODEL, D_MODEL
    print(f"\nparameters: W1 {4 * D_MODEL:,} × {D_MODEL} = {w1:,}   b1 {b1:,}   W2 {D_MODEL} × {4 * D_MODEL:,} = {w2:,}   b2 {b2}")
    print(f"            total = {w1 + b1 + w2 + b2:,}")
    assert w1 + b1 + w2 + b2 == n_params(ffn) == 4_722_432


def part7_block() -> Block:
    heading("7. One complete pre-norm block at GPT-2 small sizes: the shape of every tensor")
    torch.manual_seed(0)
    B, T = 2, 5
    block = Block(D_MODEL, N_HEADS)
    attn, ffn = block.attn, block.ffn
    x = torch.randn(B, T, D_MODEL)
    print(f"B = {B} sequences,  T = {T} tokens,  d_model = {D_MODEL},  {N_HEADS} heads of {D_MODEL // N_HEADS}\n")
    shape("input x", x)
    print("   --- x = x + Attention(LN(x)) ---")
    n1 = block.ln1(x)
    shape("LN(x)", n1)
    Qh, Kh, Vh = attn.split(attn.W_Q(n1)), attn.split(attn.W_K(n1)), attn.split(attn.W_V(n1))
    shape("Q, K, V split into heads (each)", Qh)
    scores = Qh @ Kh.transpose(-2, -1) / math.sqrt(attn.d_head)
    shape("attention scores", scores)
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    weights = torch.softmax(scores.masked_fill(mask, float("-inf")), dim=-1)
    shape("attention weights (after mask + softmax)", weights)
    heads = weights @ Vh
    shape("head outputs", heads)
    concat = heads.transpose(1, 2).reshape(B, T, D_MODEL)
    shape("concatenated", concat)
    a = attn.W_O(concat)
    shape("after the output projection W_O", a)
    x1 = x + a
    shape("x + attention output", x1)
    print("   --- x = x + FFN(LN(x)) ---")
    n2 = block.ln2(x1)
    shape("LN(x)", n2)
    hid = F.gelu(ffn.W1(n2))
    shape("feed-forward hidden layer", hid)
    f = ffn.W2(hid)
    shape("feed-forward output", f)
    out = x1 + f
    shape("output  x + FFN output", out)

    assert torch.allclose(out, block(x))
    assert out.shape == x.shape
    print("\nstep-by-step result equals Block.forward(x)   ✓")
    print("same shape in, same shape out — so blocks can be stacked")

    # the block is causal as a whole: a later token never influences an earlier position
    x2 = x.clone()
    x2[:, -1] = torch.randn(B, D_MODEL)
    assert torch.allclose(block(x2)[:, :-1], out[:, :-1])
    print("replace the last token: the block's outputs at all earlier positions are unchanged   ✓")

    # stacking: 12 blocks, each with its own weights
    stack = nn.ModuleList(Block(D_MODEL, N_HEADS) for _ in range(N_LAYERS))
    y = x
    for blk in stack:
        y = blk(y)
    print(f"\nthrough a stack of {N_LAYERS} blocks: {tuple(x.shape)} -> {tuple(y.shape)}")
    assert not torch.equal(stack[0].attn.W_Q.weight, stack[1].attn.W_Q.weight)   # separate weights
    return block


def part8_parameters(block: Block) -> None:
    heading("8. Parameters of one GPT-2 small block, by component")
    attn, ffn = n_params(block.attn), n_params(block.ffn)
    norms = n_params(block.ln1) + n_params(block.ln2)
    total = n_params(block)
    print(f"   multi-head attention   (W_Q, W_K, W_V, W_O + biases)    {attn:>10,}")
    print(f"   feed-forward network   (W1, b1, W2, b2)                 {ffn:>10,}")
    print(f"   two layer norms        (2 × (gamma + beta))             {norms:>10,}")
    print(f"   one block                                               {total:>10,}")
    print(f"   {N_LAYERS} blocks                                               {N_LAYERS * total:>10,}")
    print(f"\n   share of the block: attention {100 * attn / total:.1f}%   feed-forward {100 * ffn / total:.1f}%"
          f"   layer norms {100 * norms / total:.2f}%")
    assert (attn, ffn, norms, total) == (2_362_368, 4_722_432, 3_072, 7_087_872)
    assert attn + ffn + norms == total


if __name__ == "__main__":
    part1_causal_mask()
    part2_multi_head()
    part3_same_cost()
    part4_residual()
    part5_layer_norm()
    part6_feed_forward()
    blk = part7_block()
    part8_parameters(blk)
    print("\nAll checks passed.")
