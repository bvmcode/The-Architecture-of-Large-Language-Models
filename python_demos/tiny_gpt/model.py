"""
tiny_gpt/model.py — a complete GPT-style language model, written out in full.

Episode 15 of "The Architecture of Large Language Models".

Nothing here is imported ready-made: there is no pretrained model and no
nn.Transformer / nn.MultiheadAttention. Every part of the architecture from
Episodes 8-13 appears as a few lines of PyTorch, in the order data flows:

    text -> token ids -> token + position embeddings
         -> N x [ LayerNorm -> multi-head causal self-attention -> + residual
                  LayerNorm -> feed-forward                     -> + residual ]
         -> final LayerNorm -> output projection -> logits
         -> (training) cross-entropy loss   /   (generation) sample a token

Run this file to print the tensor shapes through one forward pass and the
parameter count:

    .venv/bin/python python_demos/tiny_gpt/model.py
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Tokenization (Episode 8): one token per character
# ---------------------------------------------------------------------------
class CharTokenizer:
    """Every distinct character of the text is one token."""

    def __init__(self, text):
        self.chars = sorted(set(text))      # the vocabulary
        self.vocab_size = len(self.chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    def encode(self, s):                    # text -> token ids
        return [self.stoi[ch] for ch in s]

    def decode(self, ids):                  # token ids -> text
        return "".join(self.itos[int(i)] for i in ids)


# ---------------------------------------------------------------------------
# The hyperparameters: chosen by us, not learned (Episode 3)
# ---------------------------------------------------------------------------
@dataclass
class GPTConfig:
    vocab_size: int = 65    # number of different tokens
    context: int = 128      # longest sequence the model can see
    d_model: int = 128      # width of every token vector
    n_heads: int = 4        # attention heads in each block
    n_layers: int = 4       # number of transformer blocks


# ---------------------------------------------------------------------------
# 2. Layer normalization (Episode 10)
# ---------------------------------------------------------------------------
class LayerNorm(nn.Module):
    """Give every token vector mean 0 and variance 1, then rescale."""

    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))   # scale
        self.beta = nn.Parameter(torch.zeros(d_model))   # shift
        self.eps = eps

    def forward(self, x):                       # x: (B, T, d_model)
        mean = x.mean(dim=-1, keepdim=True)     # one per token
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma * x + self.beta       # learned rescale


# ---------------------------------------------------------------------------
# 3. Multi-head causal self-attention (Episodes 9 and 10)
# ---------------------------------------------------------------------------
class CausalSelfAttention(nn.Module):
    """softmax(Q K^T / sqrt(d_k)) V, in several heads, causal."""

    def __init__(self, cfg):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_model // cfg.n_heads    # d_k of a head
        # three learned maps: token vector -> query, key, value
        self.W_Q = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.W_K = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.W_V = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        # one more learned map, applied after the heads are joined
        self.W_O = nn.Linear(cfg.d_model, cfg.d_model)
        # causal mask: 1 on and below the diagonal, 0 above it
        mask = torch.tril(torch.ones(cfg.context, cfg.context))
        self.register_buffer("mask", mask)          # not learned

    def split_heads(self, x):
        # (B, T, d_model) -> (B, n_heads, T, d_head)
        B, T, _ = x.shape
        x = x.view(B, T, self.n_heads, self.d_head)
        return x.transpose(1, 2)

    def forward(self, x):
        B, T, C = x.shape                     # (B, T, d_model)
        q = self.split_heads(self.W_Q(x))     # (B, heads, T, d_head)
        k = self.split_heads(self.W_K(x))     # (B, heads, T, d_head)
        v = self.split_heads(self.W_V(x))     # (B, heads, T, d_head)
        scores = q @ k.transpose(-2, -1)      # (B, heads, T, T)
        scores = scores / math.sqrt(self.d_head)
        future = self.mask[:T, :T] == 0       # True above diagonal
        scores = scores.masked_fill(future, float("-inf"))
        weights = torch.softmax(scores, dim=-1)   # rows sum to 1
        out = weights @ v                     # (B, heads, T, d_head)
        out = out.transpose(1, 2).reshape(B, T, C)   # join heads
        return self.W_O(out)                  # (B, T, d_model)


# ---------------------------------------------------------------------------
# 4. Feed-forward network (Episode 10)
# ---------------------------------------------------------------------------
class FeedForward(nn.Module):
    """Linear, GELU, linear: applied to each token on its own."""

    def __init__(self, cfg):
        super().__init__()
        self.W1 = nn.Linear(cfg.d_model, 4 * cfg.d_model)   # widen
        self.W2 = nn.Linear(4 * cfg.d_model, cfg.d_model)   # narrow

    def forward(self, x):
        h = F.gelu(self.W1(x))                # (B, T, 4 * d_model)
        return self.W2(h)                     # (B, T, d_model)


# ---------------------------------------------------------------------------
# 5. The transformer block: pre-norm, with residual connections (Episode 10)
# ---------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = LayerNorm(cfg.d_model)
        self.ff = FeedForward(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))    # residual around attention
        x = x + self.ff(self.ln2(x))      # residual around feed-forward
        return x


# ---------------------------------------------------------------------------
# 6. The whole decoder-only model (Episode 11)
# ---------------------------------------------------------------------------
class TinyGPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.context, cfg.d_model)
        self.blocks = nn.ModuleList(
            [Block(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.apply(self.init_weights)

    def init_weights(self, m):
        # small random weights, zero biases (Episode 7)
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape                      # token ids, (B, T)
        positions = torch.arange(T, device=idx.device)
        tok = self.token_emb(idx)             # (B, T, d_model)
        pos = self.pos_emb(positions)         # (T, d_model)
        x = tok + pos                         # (B, T, d_model)
        for block in self.blocks:
            x = block(x)                      # (B, T, d_model)
        x = self.ln_f(x)                      # final layer norm
        logits = self.head(x)                 # (B, T, vocab_size)
        if targets is None:
            return logits, None
        # 7. the loss: cross-entropy at every position (Ep. 5, 12)
        loss = F.cross_entropy(
            logits.view(B * T, -1),           # (B*T, vocab_size)
            targets.view(B * T))              # (B*T,) correct ids
        return logits, loss

    # -----------------------------------------------------------------------
    # 8. Generation: the autoregressive loop (Episode 13)
    # -----------------------------------------------------------------------
    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            window = idx[:, -self.cfg.context:]   # crop to context
            logits, _ = self(window)              # forward pass
            logits = logits[:, -1, :]             # last position
            logits = logits / temperature         # sharpen / flatten
            if top_k is not None:                 # keep the k best
                kth = torch.topk(logits, top_k).values[:, [-1]]
                logits = logits.masked_fill(logits < kth, -math.inf)
            probs = torch.softmax(logits, dim=-1)     # probabilities
            next_id = torch.multinomial(probs, 1)     # sample one
            idx = torch.cat([idx, next_id], dim=1)    # append it
        return idx


# ---------------------------------------------------------------------------
# Tools for looking inside: parameter count and a shape trace
# ---------------------------------------------------------------------------
def count_parameters(model):
    """Learnable parameters, grouped by component."""
    n = lambda module: sum(p.numel() for p in module.parameters())
    groups = {
        "token embeddings": n(model.token_emb),
        "position embeddings": n(model.pos_emb),
        "attention (all blocks)": sum(n(b.attn) for b in model.blocks),
        "feed-forward (all blocks)": sum(n(b.ff) for b in model.blocks),
        "layer norms": n(model.ln_f)
        + sum(n(b.ln1) + n(b.ln2) for b in model.blocks),
        "output projection": n(model.head),
    }
    groups["total"] = n(model)
    assert groups["total"] == sum(v for k, v in groups.items() if k != "total")
    return groups


@torch.no_grad()
def trace_forward(model, idx, verbose=True):
    """
    The forward pass in slow motion. Calls the model's own layers one at a
    time, records the shape of every intermediate tensor, and finally checks
    that the result is identical to model(idx). Returns [(name, shape), ...].
    """
    rows = []

    def note(name, t):
        rows.append((name, tuple(t.shape)))

    B, T = idx.shape
    note("token ids", idx)
    tok = model.token_emb(idx);                       note("token embeddings", tok)
    pos = model.pos_emb(torch.arange(T, device=idx.device))
    note("position embeddings", pos)
    x = tok + pos;                                    note("sum: x", x)
    for i, block in enumerate(model.blocks):
        a = block.attn
        h = block.ln1(x)
        q, k, v = a.split_heads(a.W_Q(h)), a.split_heads(a.W_K(h)), a.split_heads(a.W_V(h))
        scores = q @ k.transpose(-2, -1) / math.sqrt(a.d_head)
        scores = scores.masked_fill(a.mask[:T, :T] == 0, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        heads = weights @ v
        joined = heads.transpose(1, 2).reshape(B, T, -1)
        attn_out = a.W_O(joined)
        x = x + attn_out
        after_attn = x
        hidden = F.gelu(block.ff.W1(block.ln2(x)))
        ff_out = block.ff.W2(hidden)
        x = x + ff_out
        if i == 0:                                   # every block has the same shapes
            note("block 1 · layer norm", h)
            note("block 1 · Q, K, V (each), split into heads", q)
            note("block 1 · attention scores", scores)
            note("block 1 · attention weights", weights)
            note("block 1 · weights @ V", heads)
            note("block 1 · heads joined", joined)
            note("block 1 · attention output (W_O)", attn_out)
            note("block 1 · after residual", after_attn)
            note("block 1 · feed-forward hidden", hidden)
            note("block 1 · feed-forward output", ff_out)
            note("block 1 · after residual", x)
        else:
            note(f"block {i + 1} · output", x)
    x = model.ln_f(x);                                note("final layer norm", x)
    logits = model.head(x);                           note("logits", logits)
    probs = torch.softmax(logits, dim=-1);            note("softmax: probabilities", probs)

    real_logits, _ = model(idx)                       # the ordinary forward pass
    assert torch.allclose(logits, real_logits, atol=1e-5), "trace differs from forward()"
    if verbose:
        for name, shape in rows:
            print(f"  {name:<44} {str(shape)}")
    return rows


if __name__ == "__main__":
    torch.manual_seed(0)
    cfg = GPTConfig()
    model = TinyGPT(cfg)
    print(f"TinyGPT  vocab={cfg.vocab_size}  context={cfg.context}  d_model={cfg.d_model}"
          f"  heads={cfg.n_heads}  layers={cfg.n_layers}\n")
    print("Tensor shapes through one forward pass  (B = 2 sequences, T = 128 tokens)")
    trace_forward(model, torch.randint(cfg.vocab_size, (2, cfg.context)))
    print("\nLearnable parameters")
    for name, count in count_parameters(model).items():
        print(f"  {name:<28} {count:>9,}")
