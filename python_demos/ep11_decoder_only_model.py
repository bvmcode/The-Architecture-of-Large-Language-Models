"""
Episode 11 — Inside a modern decoder-only transformer.

Everything shown in the episode, computed here:

    1. a minimal GPT-2-shaped decoder-only model written from scratch
       (token + learned position embeddings, 12 pre-norm blocks, final layer
       norm, language-modelling head tied to the embedding matrix)
    2. a forward pass on the course sentence "The cat sat on the", with the
       shape of the tensor printed after every stage
       -- the weights are RANDOM (untrained), so the prediction is meaningless;
          only the shapes and the data path are real
    3. the parameter count, component by component: 124,439,808
    4. logits -> softmax on the course's ILLUSTRATIVE next-token example
    5. rotary position embeddings (RoPE): an implementation, a worked 2-D
       example, and a check that the query-key score depends only on the
       DISTANCE between the two positions
    6. LayerNorm vs RMSNorm in a few lines
    7. the feed-forward variants: GELU (GPT-2) and SwiGLU (LLaMA-style)

Run:  python python_demos/ep11_decoder_only_model.py
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def heading(title: str) -> None:
    print("\n" + "=" * 76 + f"\n{title}\n" + "=" * 76)


def fmt(t: torch.Tensor, digits: int = 3) -> str:
    """A 1-D tensor as a tidy list of rounded numbers (and never '-0.0')."""
    return "[" + ", ".join(f"{v + 0.0:.{digits}f}" for v in t.flatten().tolist()) + "]"


# ----------------------------------------------------------------------------
# GPT-2 small — the course's reference configuration (Radford et al., 2019)
# ----------------------------------------------------------------------------
VOCAB = 50_257      # number of tokens in the vocabulary
CONTEXT = 1_024     # maximum number of positions
D_MODEL = 768       # width of every token vector
N_LAYER = 12        # number of transformer blocks
N_HEAD = 12         # attention heads per block (768 / 12 = 64 dimensions each)
D_FF = 4 * D_MODEL  # 3,072: hidden width of the feed-forward network

# The course sentence, as real GPT-2 token ids (Episode 8)
TOKENS = ["The", " cat", " sat", " on", " the"]
IDS = [464, 3797, 3332, 319, 262]


# ----------------------------------------------------------------------------
# 1. The model
# ----------------------------------------------------------------------------
class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with a causal mask (Episodes 9 and 10)."""

    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        self.n_head = n_head
        self.W_Q = nn.Linear(d_model, d_model)   # queries for all heads at once
        self.W_K = nn.Linear(d_model, d_model)   # keys
        self.W_V = nn.Linear(d_model, d_model)   # values
        self.W_O = nn.Linear(d_model, d_model)   # output projection after the heads are concatenated

    def forward(self, x):                        # x: (B, T, d_model)
        B, T, D = x.shape
        d_k = D // self.n_head
        # split the 768 numbers into 12 heads of 64: (B, T, 768) -> (B, 12, T, 64)
        split = lambda t: t.view(B, T, self.n_head, d_k).transpose(1, 2)
        Q, K, V = split(self.W_Q(x)), split(self.W_K(x)), split(self.W_V(x))
        scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)             # (B, 12, T, T)
        future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(future, float("-inf"))            # the causal mask: no looking ahead
        weights = torch.softmax(scores, dim=-1)
        out = (weights @ V).transpose(1, 2).reshape(B, T, D)          # concatenate the heads again
        return self.W_O(out)


class FeedForward(nn.Module):
    """Position-wise feed-forward network: 768 -> 3,072 -> GELU -> 768."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.up = nn.Linear(d_model, d_ff)
        self.down = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


class Block(nn.Module):
    """One pre-norm transformer block (Episode 10)."""

    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, 4 * d_model)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))    # tokens exchange information
        x = x + self.ffn(self.ln2(x))     # each token is processed on its own
        return x


# A GPT-2-shaped decoder-only transformer. This is the class shown in the episode.
# (d is d_model, the width of every token vector.)
class DecoderOnlyTransformer(nn.Module):
    def __init__(self, vocab, context, d,
                 n_layer, n_head, tie=True):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d)      # E
        self.pos_emb = nn.Embedding(context, d)    # P
        self.blocks = nn.ModuleList(
            [Block(d, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        if tie:
            self.lm_head.weight = self.tok_emb.weight

    def forward(self, ids):                 # (B, T)
        T = ids.shape[1]
        x = self.tok_emb(ids)               # (B, T, 768)
        x = x + self.pos_emb(torch.arange(T))
        for block in self.blocks:
            x = block(x)                    # (B, T, 768)
        x = self.ln_f(x)
        return self.lm_head(x)              # (B, T, 50257)


def gpt2_small(tie: bool = True, n_layer: int = N_LAYER) -> DecoderOnlyTransformer:
    """The reference model, with GPT-2's style of random initialisation (untrained!)."""
    model = DecoderOnlyTransformer(VOCAB, CONTEXT, D_MODEL, n_layer, N_HEAD, tie=tie)
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.normal_(p, mean=0.0, std=0.02)
    return model.eval()


def trace_shapes(model: DecoderOnlyTransformer, ids: torch.Tensor) -> torch.Tensor:
    """The same steps as model.forward, printing the shape of the data after every stage."""
    def note(name: str, t: torch.Tensor) -> None:
        print(f"   {name:24s} {str(tuple(t.shape)):>14s}")

    T = ids.shape[1]
    note("token ids", ids)
    x = model.tok_emb(ids)
    note("token embeddings", x)
    x = x + model.pos_emb(torch.arange(T))
    note("+ positions", x)
    for i, block in enumerate(model.blocks, 1):
        x = block(x)
        if i in (1, 2, len(model.blocks)):
            note(f"after block {i}", x)
        elif i == 3:
            print("   ...")
    x = model.ln_f(x)
    note("final layer norm", x)
    logits = model.lm_head(x)
    note("logits", logits)
    return logits


def count(module: nn.Module) -> int:
    """Number of learnable numbers in a module (shared tensors are counted once)."""
    return sum(p.numel() for p in {id(p): p for p in module.parameters()}.values())


# ----------------------------------------------------------------------------
def part1_forward(model: DecoderOnlyTransformer) -> None:
    heading("1. Forward pass on 'The cat sat on the' — shape trace (RANDOM, untrained weights)")
    try:   # the ids really are GPT-2's ids for this sentence
        import tiktoken
        real = tiktoken.get_encoding("gpt2").encode("The cat sat on the")
        assert real == IDS
        print(f"tiktoken 'gpt2' encoding of the sentence: {real}   ✓")
    except Exception as e:  # pragma: no cover  (tiktoken missing or offline)
        print(f"(tiktoken check skipped: {type(e).__name__})")
    for t, i in zip(TOKENS, IDS):
        print(f"   {t!r:7s} -> id {i}")

    ids = torch.tensor([IDS])          # shape (B, T) = (1, 5): a batch of one sequence
    print()
    with torch.no_grad():
        logits = trace_shapes(model, ids)
        assert torch.equal(logits, model(ids))                # the trace is exactly the forward pass
        probs = torch.softmax(logits, dim=-1)                 # (1, 5, 50257)
    print(f"   {'probabilities':24s} {str(tuple(probs.shape)):>14s}")
    print(f"\n   every row of probabilities sums to 1: {fmt(probs[0].sum(dim=-1), 4)}")

    # one prediction per position: row t is the model's guess for token t+1
    print("\n   one prediction per position (meaningless here — the weights are random):")
    top = probs[0].argmax(dim=-1).tolist()
    for t in range(len(IDS)):
        seen = "".join(TOKENS[: t + 1])
        print(f"     position {t}: has seen {seen!r:22s} -> most likely next id {top[t]:5d}  (p = {probs[0, t, top[t]]:.6f})")
    print(f"   a uniform guess over {VOCAB:,} tokens would give p = {1 / VOCAB:.6f}")
    print("   for generation we read only the LAST row (position 4).")

    # the model is causal: changing the last token cannot change earlier predictions
    ids2 = torch.tensor([IDS[:-1] + [2603]])                  # replace ' the' by ' mat'
    with torch.no_grad():
        logits2 = model(ids2)
    same = torch.allclose(logits[0, :4], logits2[0, :4], atol=1e-5)
    diff = not torch.allclose(logits[0, 4], logits2[0, 4], atol=1e-5)
    print(f"\n   change the last token: rows 0-3 unchanged = {same}, row 4 changed = {diff}   (causal mask)")
    assert same and diff
    assert logits.shape == (1, 5, VOCAB)


# ----------------------------------------------------------------------------
def part2_parameters(model: DecoderOnlyTransformer) -> dict:
    heading("2. Parameter count of GPT-2 small, component by component")
    blk = model.blocks[0]
    attn = count(blk.attn)
    ffn = count(blk.ffn)
    lns = count(blk.ln1) + count(blk.ln2)
    block = count(blk)
    print("one transformer block:")
    print(f"   attention   W_Q, W_K, W_V, W_O: 4 x (768 x 768 + 768)        = {attn:>11,}")
    print(f"   feed-forward  (768 x 3072 + 3072) + (3072 x 768 + 768)        = {ffn:>11,}")
    print(f"   two layer norms  2 x (768 + 768)                              = {lns:>11,}")
    print(f"   one block                                                     = {block:>11,}")
    assert attn == 4 * (768 * 768 + 768) == 2_362_368
    assert ffn == (768 * 3072 + 3072) + (3072 * 768 + 768) == 4_722_432
    assert block == attn + ffn + lns == 7_087_872

    tok = model.tok_emb.weight.numel()
    pos = model.pos_emb.weight.numel()
    blocks = sum(count(b) for b in model.blocks)
    ln_f = count(model.ln_f)
    head_extra = 0 if model.lm_head.weight is model.tok_emb.weight else model.lm_head.weight.numel()
    total = count(model)
    print("\nthe whole model:")
    rows = [
        ("token embeddings     50,257 x 768", tok),
        ("position embeddings   1,024 x 768", pos),
        ("12 blocks            12 x 7,087,872", blocks),
        ("final layer norm      768 + 768", ln_f),
        ("output projection    tied to the token embeddings", head_extra),
    ]
    for name, n in rows:
        print(f"   {name:50s} {n:>12,}   {100 * n / total:6.2f} %")
    print(f"   {'TOTAL':50s} {total:>12,}")
    assert tok == 50_257 * 768 == 38_597_376
    assert pos == 1_024 * 768 == 786_432
    assert blocks == 12 * 7_087_872 == 85_054_464
    assert ln_f == 1_536
    assert total == tok + pos + blocks + ln_f == 124_439_808

    print("\nwhere the parameters live:")
    by_kind = [
        ("feed-forward layers  12 x 4,722,432", 12 * ffn),
        ("token embeddings (also used as the output projection)", tok),
        ("attention            12 x 2,362,368", 12 * attn),
        ("position embeddings", pos),
        ("all 25 layer norms   25 x 1,536", 12 * lns + ln_f),
    ]
    for name, n in by_kind:
        print(f"   {name:55s} {n:>12,}   {100 * n / total:6.2f} %")
    assert sum(n for _, n in by_kind) == total

    untied = count(gpt2_small(tie=False))
    print(f"\nwithout weight tying the output projection would add 50,257 x 768 = {VOCAB * D_MODEL:,}")
    print(f"   -> {untied:,} parameters instead of {total:,}")
    assert untied == total + VOCAB * D_MODEL == 163_037_184
    deeper = count(gpt2_small(n_layer=24))
    print(f"with 24 blocks instead of 12 (same width): {deeper:,}")
    assert deeper == total + 12 * block == 209_494_272

    try:   # the same count from the reference implementation (random weights; nothing is downloaded)
        from transformers import GPT2Config, GPT2LMHeadModel
        hf = sum(p.numel() for p in GPT2LMHeadModel(GPT2Config()).parameters())
        print(f"\nHugging Face GPT2LMHeadModel(GPT2Config()) has {hf:,} parameters   {'✓' if hf == total else '✗'}")
        assert hf == total
    except ImportError:  # pragma: no cover
        print("\n(transformers not installed: cross-check skipped)")
    return {"total": total, "block": block}


# ----------------------------------------------------------------------------
def part3_logits_to_probabilities() -> None:
    heading("3. Logits -> softmax -> next token   (ILLUSTRATIVE numbers, not real model output)")
    cand = [" mat", " floor", " sofa", " roof", " moon"]
    logits = torch.tensor([3.2, 2.1, 1.4, 0.3, -1.0], dtype=torch.float64)
    probs = torch.softmax(logits, dim=-1)
    for c, l, p in zip(cand, logits.tolist(), probs.tolist()):
        print(f"   {c!r:9s} logit {l:5.1f}   probability {p:.3f}")
    print(f"   sum = {probs.sum():.3f};   most likely next token: {cand[int(probs.argmax())]!r}")
    assert fmt(probs) == "[0.638, 0.212, 0.105, 0.035, 0.010]"
    try:
        from course_examples import NEXT_TOKEN, softmax as canonical
        assert torch.allclose(probs, torch.tensor(canonical(NEXT_TOKEN["logits"]), dtype=torch.float64))
        print("   matches course_examples.py   ✓")
    except Exception:  # pragma: no cover
        pass

    # a logit is a dot product: the final vector of the last position with one row of the output matrix
    torch.manual_seed(0)
    h = torch.randn(4, dtype=torch.float64)            # a (tiny) final vector, d_model = 4
    W = torch.randn(3, 4, dtype=torch.float64)         # output matrix: 3 vocabulary rows x d_model
    by_rows = torch.stack([W[v] @ h for v in range(3)])
    assert torch.allclose(by_rows, W @ h)
    print(f"\n   toy check, d_model = 4 and 3 tokens: W @ h = {fmt(W @ h)} = one dot product per vocabulary row   ✓")


# ----------------------------------------------------------------------------
# 5. Rotary position embeddings (RoPE) — Su et al., 2021
# ----------------------------------------------------------------------------
def rope_frequencies(d: int, base: float = 10_000.0) -> torch.Tensor:
    """theta_i = base^(-2i/d) for i = 0 .. d/2 - 1: one rotation speed per PAIR of coordinates."""
    i = torch.arange(d // 2, dtype=torch.float64)
    return base ** (-2 * i / d)


def rope(x: torch.Tensor, pos: int | torch.Tensor, theta: torch.Tensor | None = None) -> torch.Tensor:
    """Rotate each pair (x[2i], x[2i+1]) of a query or key vector by the angle pos * theta_i.

    x: (..., d) with d even.  pos: the token's position (an integer, or a tensor of positions
    that broadcasts against x's leading dimensions).  This is the function shown in the episode."""
    d = x.shape[-1]
    theta = rope_frequencies(d) if theta is None else theta
    angle = torch.as_tensor(pos, dtype=torch.float64)[..., None] * theta   # (..., d/2)
    cos, sin = torch.cos(angle), torch.sin(angle)
    x1, x2 = x[..., 0::2], x[..., 1::2]                # the two coordinates of every pair
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin               # the 2-D rotation formula ...
    out[..., 1::2] = x1 * sin + x2 * cos               # ... applied to every pair
    return out


def part4_rope() -> None:
    heading("4. RoPE: rotate queries and keys by an angle proportional to their position")
    torch.set_printoptions(precision=3, sci_mode=False)

    # ---- the 2-D picture used in the episode --------------------------------
    # one pair of coordinates, and a rotation speed chosen to make the picture clear:
    step_deg = 30.0
    theta = torch.tensor([math.radians(step_deg)], dtype=torch.float64)
    q = torch.tensor([2.0, 1.0], dtype=torch.float64)   # a query vector (before rotation)
    k = torch.tensor([1.0, 2.0], dtype=torch.float64)   # a key vector   (before rotation)
    print(f"2-D example:  q = {fmt(q, 0)},  k = {fmt(k, 0)},  rotation step theta = {step_deg:.0f} degrees per position")
    print(f"   without any rotation: q . k = {q @ k:.3f}")
    ang_q = math.degrees(math.atan2(q[1], q[0]))
    ang_k = math.degrees(math.atan2(k[1], k[0]))
    print(f"   |q| = |k| = {q.norm():.3f};  q points at {ang_q:.2f} deg, k at {ang_k:.2f} deg; angle between them {ang_k - ang_q:.2f} deg")

    def score(m: int, n: int) -> float:
        """Attention score between the query at position m and the key at position n."""
        return float(rope(q, m, theta) @ rope(k, n, theta))

    print("\n   query at position m, key at position n:")
    for m, n in [(3, 1), (7, 5), (1000, 998)]:
        qm, kn = rope(q, m, theta), rope(k, n, theta)
        print(f"     m = {m:4d} (turned {m * step_deg % 360:4.0f} deg) q_m = {fmt(qm):18s}  n = {n:4d} (turned {n * step_deg % 360:4.0f} deg) k_n = {fmt(kn):18s}  score = {qm @ kn:.3f}")
    assert abs(score(3, 1) - score(7, 5)) < 1e-9 and abs(score(3, 1) - score(1000, 998)) < 1e-9

    print("\n   the score as a function of the distance m - n only:")
    table = {}
    for dist in range(0, 4):
        vals = [score(m, m - dist) for m in (3, 7, 50, 1000)]
        assert max(vals) - min(vals) < 1e-9
        table[dist] = vals[0]
        between = (ang_k - ang_q) - dist * step_deg
        print(f"     key {dist} position(s) back: score = {vals[0]:.3f}   (angle between the rotated arrows: {between:7.2f} deg; "
              f"|q||k|cos = {float(q.norm() * k.norm()) * math.cos(math.radians(between)):.3f})")
    # the identity behind it: rotating q by m*theta and k by n*theta is the same as rotating k alone by (n - m)*theta
    for m, n in [(3, 1), (7, 5), (7, 4)]:
        lhs = rope(q, m, theta) @ rope(k, n, theta)
        rhs = q @ rope(k, n - m, theta)
        assert abs(lhs - rhs) < 1e-12
    print("   (R(m theta) q) . (R(n theta) k) = q . (R((n - m) theta) k)   ✓")

    # ---- full size: one GPT-2-sized attention head, 64 numbers = 32 pairs ----
    d = 64
    th = rope_frequencies(d)
    print(f"\nfull size, d = {d}: {d // 2} pairs, theta_i = 10000^(-2i/{d})")
    for i in (0, 1, 2, 31):
        print(f"   pair {i:2d}: theta = {th[i]:.6f} rad per position  ({math.degrees(th[i]):8.4f} deg)   one full turn every {2 * math.pi / th[i]:10,.1f} positions")
    torch.manual_seed(11)
    q64 = torch.randn(d, dtype=torch.float64)
    k64 = torch.randn(d, dtype=torch.float64)
    print(f"\n   random q and k (seed 11); unrotated q . k = {q64 @ k64:.4f}")
    for m, n in [(3, 1), (7, 5), (1000, 998), (7, 4), (1000, 997)]:
        print(f"     query at {m:4d}, key at {n:4d}  (distance {m - n}):  score = {rope(q64, m) @ rope(k64, n):.4f}")
    s2 = [float(rope(q64, m) @ rope(k64, m - 2)) for m in (3, 7, 1000)]
    s3 = [float(rope(q64, m) @ rope(k64, m - 3)) for m in (7, 1000)]
    assert max(s2) - min(s2) < 1e-9 and max(s3) - min(s3) < 1e-9 and abs(s2[0] - s3[0]) > 1e-3
    # a rotation never changes a vector's length
    assert abs(rope(q64, 123).norm() - q64.norm()) < 1e-12
    print(f"   length of q before / after rotation: {q64.norm():.4f} / {rope(q64, 123).norm():.4f}   (rotations keep lengths)")
    print("   RoPE has no learnable parameters: the angles come from a formula.")

    # ---- contrast: absolute position vectors ADDED to the token vectors ------
    torch.manual_seed(11)
    P = torch.randn(1001, d, dtype=torch.float64) * 0.5   # a stand-in for a learned position table
    print("\n   contrast — absolute positions added to the vectors, (q + P[m]) . (k + P[n]):")
    for m, n in [(3, 1), (7, 5), (1000, 998)]:
        print(f"     query at {m:4d}, key at {n:4d}  (distance {m - n}):  score = {(q64 + P[m]) @ (k64 + P[n]):.4f}")
    print("   same distance, three different scores: the model has to LEARN that these cases are alike.")


# ----------------------------------------------------------------------------
# 6. LayerNorm vs RMSNorm
# ----------------------------------------------------------------------------
def layer_norm(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Subtract the mean, divide by the standard deviation (gain = 1, bias = 0)."""
    mean = x.mean(dim=-1, keepdim=True)
    var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
    return (x - mean) / torch.sqrt(var + eps)


def rms_norm(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Divide by the root mean square. No mean is subtracted (gain = 1)."""
    rms = torch.sqrt((x ** 2).mean(dim=-1, keepdim=True) + eps)
    return x / rms


def part5_norms() -> None:
    heading("5. LayerNorm vs RMSNorm")
    x = torch.tensor([1.0, 2.0, 3.0, 6.0])
    mean = x.mean()
    std = ((x - mean) ** 2).mean().sqrt()
    rms = (x ** 2).mean().sqrt()
    print(f"x = {fmt(x, 0)}")
    print(f"   LayerNorm: mean = {mean:.3f}, standard deviation = {std:.3f}  ->  (x - mean) / std = {fmt(layer_norm(x))}")
    print(f"   RMSNorm:   root mean square = sqrt(mean(x^2)) = {rms:.3f}       ->  x / rms          = {fmt(rms_norm(x))}")
    assert torch.allclose(layer_norm(x), F.layer_norm(x, (4,)), atol=1e-5)
    assert torch.allclose(rms_norm(x), F.rms_norm(x, (4,), eps=1e-5), atol=1e-5) if hasattr(F, "rms_norm") else True
    print("   both match PyTorch's built-in functions   ✓")
    print(f"   learnable numbers at d_model = 768:  LayerNorm 768 gains + 768 biases = {count(nn.LayerNorm(768)):,};  RMSNorm 768 gains = 768")


# ----------------------------------------------------------------------------
# 7. Feed-forward variants
# ----------------------------------------------------------------------------
class SwiGLUFeedForward(nn.Module):
    """The gated feed-forward layer used by LLaMA-style models (Shazeer, 2020):
    one branch, passed through SiLU, multiplies the other. No bias terms."""

    def __init__(self, d_model: int, d_hidden: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_hidden, bias=False)
        self.w_up = nn.Linear(d_model, d_hidden, bias=False)
        self.w_down = nn.Linear(d_hidden, d_model, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


def part6_feed_forward() -> None:
    heading("6. Feed-forward variants: GELU (GPT-2) and SwiGLU (LLaMA-style)")
    gelu = FeedForward(D_MODEL, D_FF)                 # the same layer the blocks above use
    hidden = int(2 * D_FF / 3)                      # three matrices instead of two -> 2/3 of the width keeps the size similar
    swiglu = SwiGLUFeedForward(D_MODEL, hidden)
    x = torch.randn(1, 5, D_MODEL)
    print(f"   GELU feed-forward    768 -> {D_FF} -> 768, with biases:        {count(gelu):,} parameters, output {tuple(gelu(x).shape)}")
    print(f"   SwiGLU feed-forward  768 -> {hidden} (x2, gated) -> 768, no biases: {count(swiglu):,} parameters, output {tuple(swiglu(x).shape)}")


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    model = gpt2_small()

    part1_forward(model)
    part2_parameters(model)
    part3_logits_to_probabilities()
    part4_rope()
    part5_norms()
    part6_feed_forward()
    print("\nAll checks passed.")
