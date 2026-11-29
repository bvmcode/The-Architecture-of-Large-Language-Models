"""
ep16_two_flows.py — one small transformer, used both ways.

Episode 16 of "The Architecture of Large Language Models" claims that the
INFERENCE flow and the TRAINING flow of a language model share one thing — the
same forward pass through the same parameters — and differ in everything
around it. This file makes that claim concrete with a single, small,
decoder-only transformer and ONE `forward` function:

  Part 1  the inference flow
          text → ids → embeddings (+ positions) → blocks → logits → softmax
          → sampled token → append → run again        (parameters only READ)

  Part 2  the training flow
          the same forward pass on text whose next tokens are known
          → cross-entropy loss → backward() → AdamW update   (parameters WRITTEN)

  Part 3  more of the same writing, then the same reading again

  Part 4  a printed summary of what the two flows share and how they differ

  Part 5  the reference numbers quoted in the episode (GPT-2 small shapes and
          parameter count, the illustrative next-token example, TinyNet)

The file is self-contained: it needs only PyTorch (and, optionally, tiktoken
for the real GPT-2 token ids of the course sentence).

Run:  .venv/bin/python python_demos/ep16_two_flows.py
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(16)

# ----------------------------------------------------------------------------
# A tiny character-level "tokenizer": every distinct character is one token.
# ----------------------------------------------------------------------------
CORPUS = ("the cat sat on the mat. the dog sat on the log. "
          "the cat saw the dog. the dog saw the cat. ") * 6
CHARS = sorted(set(CORPUS))
STOI = {ch: i for i, ch in enumerate(CHARS)}
ITOS = {i: ch for ch, i in STOI.items()}


def encode(text: str) -> list[int]:
    return [STOI[ch] for ch in text]


def decode(ids: list[int]) -> str:
    return "".join(ITOS[i] for i in ids)


# ----------------------------------------------------------------------------
# The model: a pre-norm, decoder-only transformer (the course's reference
# architecture), written as compactly as clarity allows.
# ----------------------------------------------------------------------------
class Block(nn.Module):
    """x = x + Attention(Norm(x));  x = x + FeedForward(Norm(x))"""

    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        self.n_head = n_head
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)      # W_Q, W_K, W_V in one matrix
        self.proj = nn.Linear(d_model, d_model)         # mixes the heads back together
        self.norm2 = nn.LayerNorm(d_model)
        self.w1 = nn.Linear(d_model, 4 * d_model)       # W1, b1: widen
        self.w2 = nn.Linear(4 * d_model, d_model)       # W2, b2: narrow back

    def attention(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        d_k = D // self.n_head
        q, k, v = self.qkv(x).view(B, T, 3, self.n_head, d_k).permute(2, 0, 3, 1, 4)   # each (B, heads, T, d_k)
        scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)                              # QKᵀ / √d_k
        future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(future, float("-inf"))                             # causal mask
        weights = torch.softmax(scores, dim=-1)                                        # each row sums to 1
        out = (weights @ v).transpose(1, 2).reshape(B, T, D)                           # softmax(...) V, heads joined
        return self.proj(out)

    def feed_forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.gelu(self.w1(x)))               # W2 · GELU(W1 x + b1) + b2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.norm1(x))            # residual connection: x + f(x)
        x = x + self.feed_forward(self.norm2(x))         # and again
        return x


class TinyTransformer(nn.Module):
    def __init__(self, vocab: int, d_model: int = 32, n_layer: int = 2, n_head: int = 4, context: int = 32):
        super().__init__()
        self.context = context
        self.tok_emb = nn.Embedding(vocab, d_model)      # E: one row per token
        self.pos_emb = nn.Embedding(context, d_model)    # P: one row per position
        self.blocks = nn.ModuleList([Block(d_model, n_head) for _ in range(n_layer)])
        self.norm = nn.LayerNorm(d_model)
        self.unembed = nn.Linear(d_model, vocab, bias=False)

    def forward(self, ids: torch.Tensor, trace: bool = False) -> torch.Tensor:
        """THE forward pass. Used unchanged by generation (Part 1) and by training (Part 2)."""
        def show(stage: str, t: torch.Tensor) -> None:
            if trace:
                print(f"    {stage:34s} {str(tuple(t.shape)):14s} {t.dtype}")

        B, T = ids.shape
        show("token ids", ids)
        x = self.tok_emb(ids)                            # x = E[id]
        show("token embeddings  E[id]", x)
        x = x + self.pos_emb(torch.arange(T))            # + P[position]
        show("+ positions  P[0..T-1]", x)
        for i, block in enumerate(self.blocks):
            x = block(x)
            show(f"after block {i + 1}", x)
        x = self.norm(x)
        show("final norm", x)
        logits = self.unembed(x)                         # one score per vocabulary entry, at every position
        show("logits", logits)
        return logits


def snapshot(model: nn.Module) -> torch.Tensor:
    """All parameters copied into one long vector, so we can tell whether anything changed."""
    return torch.cat([p.detach().flatten().clone() for p in model.parameters()])


# ----------------------------------------------------------------------------
# Flow 1 — inference: forward pass only, parameters frozen, output fed back in.
# ----------------------------------------------------------------------------
@torch.no_grad()
def next_token(model, ids, gen):
    logits = model(ids)          # the forward pass
    probs = torch.softmax(logits[:, -1, :], dim=-1)
    return torch.multinomial(probs, 1, generator=gen)


def generate(model: TinyTransformer, prompt: str, n_new: int, seed: int = 0) -> str:
    gen = torch.Generator().manual_seed(seed)
    ids = torch.tensor([encode(prompt)])                         # shape (1, T)
    for _ in range(n_new):
        nxt = next_token(model, ids[:, -model.context:], gen)    # never more than the context length
        ids = torch.cat([ids, nxt], dim=1)                       # append, and go round again
    return decode(ids[0].tolist())


# ----------------------------------------------------------------------------
# Flow 2 — training: the same forward pass + loss + backward pass + update.
# ----------------------------------------------------------------------------
def training_step(model, optimizer, x, y):
    logits = model(x)            # the SAME forward pass
    loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
    optimizer.zero_grad()
    loss.backward()              # a gradient for every parameter
    optimizer.step()             # the update
    return loss


def get_batch(data: torch.Tensor, batch_size: int, T: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    starts = torch.randint(0, len(data) - T - 1, (batch_size,), generator=gen)
    x = torch.stack([data[s:s + T] for s in starts])             # inputs
    y = torch.stack([data[s + 1:s + T + 1] for s in starts])     # targets: the same text, shifted by one
    return x, y


def main() -> None:
    rule = "=" * 76
    model = TinyTransformer(vocab=len(CHARS))
    n_params = sum(p.numel() for p in model.parameters())
    data = torch.tensor(encode(CORPUS))
    prompt = "the cat sat on the"

    print(rule + "\nThe model\n" + rule)
    print(f"  vocabulary: {len(CHARS)} characters {''.join(CHARS)!r}")
    print(f"  d_model 32, 2 blocks, 4 heads, context 32  →  {n_params:,} parameters")

    # ------------------------------------------------------------------ Part 1
    print("\n" + rule + "\nPart 1 — the INFERENCE flow (untrained parameters)\n" + rule)
    print(f"  text:   {prompt!r}")
    print(f"  ids:    {encode(prompt)}")
    print("  shapes through one forward pass:")
    before = snapshot(model)
    with torch.no_grad():
        ids = torch.tensor([encode(prompt)])
        logits = model(ids, trace=True)
        last = logits[:, -1, :]                                  # scores for the NEXT token only
        probs = torch.softmax(last, dim=-1)                      # pᵢ = e^zᵢ / Σ e^zⱼ
        nxt = torch.multinomial(probs, 1, generator=torch.Generator().manual_seed(0))
    print(f"    {'logits at the last position':34s} {str(tuple(last.shape)):14s}")
    print(f"    {'softmax → probabilities':34s} {str(tuple(probs.shape)):14s} sum = {probs.sum().item():.4f}")
    print(f"    {'sampled token id':34s} {str(tuple(nxt.shape)):14s} id {nxt.item()} = {ITOS[nxt.item()]!r}")
    out = generate(model, prompt, n_new=24)
    after = snapshot(model)
    print(f"  append and repeat, 24 times → {out!r}")
    print(f"  parameters changed during generation: {not torch.equal(before, after)}")

    # ------------------------------------------------------------------ Part 2
    print("\n" + rule + "\nPart 2 — the TRAINING flow (one step)\n" + rule)
    gen = torch.Generator().manual_seed(1)
    x, y = get_batch(data, batch_size=16, T=24, gen=gen)
    print(f"  inputs  x {tuple(x.shape)}: {decode(x[0].tolist())!r}")
    print(f"  targets y {tuple(y.shape)}: {decode(y[0].tolist())!r}   (shifted by one)")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

    w_before = model.blocks[0].w1.weight[0, 0].item()
    loss = training_step(model, optimizer, x, y)     # forward + loss + backward + update
    g = model.blocks[0].w1.weight.grad[0, 0].item()
    n_grads = sum(p.grad.numel() for p in model.parameters() if p.grad is not None)
    w_after = model.blocks[0].w1.weight[0, 0].item()
    with torch.no_grad():
        loss_after = F.cross_entropy(model(x).flatten(0, 1), y.flatten())

    changed = (snapshot(model) != after).sum().item()
    print(f"  loss before the step:  {loss.item():.3f}    (−ln(1/{len(CHARS)}) = {math.log(len(CHARS)):.3f} would be pure guessing)")
    print(f"  gradients computed:    {n_grads:,} — one per parameter")
    print(f"  one weight, W1[0,0]:   {w_before:+.4f} → {w_after:+.4f}   (its gradient was {g:+.4f})")
    print(f"  parameters changed:    {changed:,} of {n_params:,}")
    print(f"  loss on the same batch after the step:  {loss_after.item():.3f}")
    assert loss_after.item() < loss.item()

    # ------------------------------------------------------------------ Part 3
    print("\n" + rule + "\nPart 3 — repeat the training step, then run the inference flow again\n" + rule)
    for step in range(2, 401):
        xb, yb = get_batch(data, 16, 24, gen)
        l = training_step(model, optimizer, xb, yb)
        if step in (10, 50, 100, 200, 400):
            print(f"  step {step:3d}: loss {l.item():.3f}")
    trained = snapshot(model)
    out2 = generate(model, prompt, n_new=24)
    print(f"  generate again → {out2!r}")
    print(f"  parameters changed during generation: {not torch.equal(trained, snapshot(model))}")

    # ------------------------------------------------------------------ Part 4
    print("\n" + rule + "\nPart 4 — the two flows, side by side\n" + rule)
    rows = [
        ("", "TRAINING", "INFERENCE"),
        ("forward pass", "model.forward(ids)", "model.forward(ids)   ← the same function"),
        ("input", "text whose next token is known", "a prompt; then its own output"),
        ("after the logits", "cross-entropy against the targets", "softmax, then pick one token"),
        ("backward pass", "yes: loss.backward()", "no"),
        ("parameters", "changed by the optimizer (written)", "frozen (only read)"),
        ("repeats", "over many batches of data", "once per generated token"),
    ]
    for a, b, c in rows:
        print(f"  {a:18s} {b:36s} {c}")
    print("  The parameters are the only thing that connects the two flows:")
    print("  training writes them; inference reads them.")

    # ------------------------------------------------------------------ Part 5
    print("\n" + rule + "\nPart 5 — reference numbers quoted in the episode\n" + rule)
    # (a) the course sentence through GPT-2 small: shapes only, no weights needed
    V, D, L, H, CTX, FF = 50_257, 768, 12, 12, 1_024, 3_072
    try:
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        ids = enc.encode("The cat sat on the")
        print(f"  GPT-2 token ids of 'The cat sat on the': {ids};  ' mat' = {enc.encode(' mat')}")
    except Exception:  # tiktoken missing or offline: fall back to the known ids
        ids = [464, 3797, 3332, 319, 262]
        print(f"  GPT-2 token ids of 'The cat sat on the': {ids}  (tiktoken unavailable; known values)")
    T = len(ids)
    print(f"  shapes for T = {T} tokens in GPT-2 small (B = 1):")
    for name, shape in [("token ids", (1, T)), ("embeddings", (1, T, D)), ("+ positions", (1, T, D)),
                        ("attention weights, per block", (1, H, T, T)), ("feed-forward hidden", (1, T, FF)),
                        ("after each of 12 blocks", (1, T, D)), ("logits, all positions", (1, T, V)),
                        ("logits, last position", (V,)), ("probabilities", (V,))]:
        print(f"    {name:30s} {shape}")
    emb, pos = V * D, CTX * D
    attn = (D * 3 * D + 3 * D) + (D * D + D)             # W_Q, W_K, W_V (+ biases) and the output projection
    ffn = (D * FF + FF) + (FF * D + D)                   # W1, b1, W2, b2
    norms = 2 * (2 * D)                                  # two layer norms: gain and bias each
    block = attn + ffn + norms
    total = emb + pos + L * block + 2 * D                # + final norm; the unembedding reuses E (weight tying)
    print(f"  GPT-2 small parameters: E {emb:,} + P {pos:,} + {L} × {block:,} + final norm {2 * D:,} = {total:,}")
    print(f"    per block: attention {attn:,}, feed-forward {ffn:,}, norms {norms:,}")

    # (b) the illustrative next-token example (NOT real model output)
    cands = [" mat", " floor", " sofa", " roof", " moon"]
    logits = torch.tensor([3.2, 2.1, 1.4, 0.3, -1.0], dtype=torch.float64)
    probs = torch.softmax(logits, dim=0)
    print("  illustrative next-token example:")
    print("    " + ", ".join(f"{c!r} {p:.3f}" for c, p in zip(cands, probs.tolist())))
    print(f"    loss for target ' mat': −ln {probs[0].item():.3f} = {-math.log(probs[0].item()):.3f}")

    # (c) TinyNet: forward, loss, one gradient-descent update
    def tinynet(W1, b1, W2, b2):
        x, y = torch.tensor([1.0, 2.0], dtype=torch.float64), 2.0
        a1 = torch.sigmoid(W1 @ x + b1)                  # hidden layer: z = Wx + b, a = σ(z)
        y_hat = W2 @ a1 + b2                             # linear output
        return a1, y_hat, 0.5 * (y_hat - y) ** 2
    params = [torch.tensor(v, dtype=torch.float64, requires_grad=True)
              for v in ([[0.5, -0.3], [0.8, 0.2]], [0.1, -0.2], [[0.6, 0.9]], [0.1])]
    a1, y_hat, L0 = tinynet(*params)
    L0.sum().backward()
    with torch.no_grad():
        for p in params:
            p -= 0.1 * p.grad                            # w ← w − η · ∂L/∂w, with η = 0.1
    _, y_hat2, L1 = tinynet(*params)
    print(f"  TinyNet: a = [{a1[0].item():.3f}, {a1[1].item():.3f}], ŷ = {y_hat.item():.3f}, L = {L0.item():.3f};"
          f"  after one update ŷ = {y_hat2.item():.3f}, L = {L1.item():.3f}")


if __name__ == "__main__":
    main()
