"""
Episode 12 — How an LLM is actually trained.

A complete, small pretraining pipeline. Every number and every curve shown in
the episode is printed by this file:

     1. data            collect raw documents -> clean -> deduplicate -> filter
     2. tokenization    the whole corpus becomes ONE long stream of token ids
     3. inputs/targets  the targets are the inputs shifted by one position
     4. the model       a small pre-norm, decoder-only transformer (Episodes 10-11)
     5. sanity check    a fresh model's loss is about ln(vocabulary size)
     6. one iteration   forward -> logits -> cross-entropy -> backward -> AdamW step
     7. the schedule    learning-rate warm-up, then cosine decay
     8. accumulation    4 small batches give the same gradient as 1 large batch
     9. the run         a short real training run: training / validation loss, perplexity
                        (and 9b: the same model on a tiny slice of the data — overfitting)
    10. what it learned next-token probabilities before and after, against the data
    11. checkpoint      save the parameters AND the optimizer state, reload, compare
    12. parameters      what a parameter is; parameters vs. neurons in GPT-2 small

The training text is a TOY corpus written by a small sentence generator (part 1),
so that the file is self-contained and runs in a few minutes on a laptop CPU. A real LLM is trained on text from the web, books and code, and on vastly
more of it — the procedure is the same.

Run:  python python_demos/ep12_training_step.py
      python python_demos/ep12_training_step.py --export arrays.json   (also saves the arrays the animation uses)

Printed values can differ in the last digits on other hardware or PyTorch versions.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import sys
import tempfile
import time

import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_

EXPORT: dict = {}                        # arrays used by the animation (written with --export)
SEED = 12
torch.manual_seed(SEED)

enc = tiktoken.get_encoding("gpt2")      # the real GPT-2 tokenizer (Episode 8)
VOCAB = enc.n_vocab                      # 50,257 tokens
END_OF_TEXT = enc.eot_token              # 50256, the special token GPT-2 puts between documents


def heading(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def show(ids) -> str:
    """Token ids -> the token strings, so a batch can be read by a person."""
    return " ".join(repr(enc.decode([int(i)])) for i in ids)


# =============================================================================
# 1. Data: collect -> clean -> deduplicate -> filter
# =============================================================================
# The "world" our toy text describes. Where somebody sits depends on WHO sits
# there — the model is never told this; it has to find it in the text.
SUBJECTS = {"cat": 0.30, "dog": 0.30, "bird": 0.20, "child": 0.20}
ADJECTIVES = ["small", "old", "happy", "quiet"]            # used in 25% of sentences
VERBS = {"sat": 0.40, "slept": 0.25, "stood": 0.15, "jumped": 0.10, "played": 0.10}
PREPOSITIONS = {"on": 0.70, "under": 0.15, "near": 0.15}
PLACES_ON = {                                              # after "... on the"
    "cat":   {"mat": 0.64, "floor": 0.21, "sofa": 0.10, "roof": 0.04, "moon": 0.01},
    "dog":   {"floor": 0.45, "rug": 0.25, "grass": 0.20, "sofa": 0.10},
    "bird":  {"roof": 0.50, "fence": 0.30, "branch": 0.20},
    "child": {"chair": 0.40, "floor": 0.30, "sofa": 0.20, "grass": 0.10},
}
PLACES_UNDER = {"table": 0.50, "bed": 0.30, "tree": 0.20}  # after "... under the"
PLACES_NEAR = {"door": 0.40, "window": 0.35, "wall": 0.25}  # after "... near the"


def pick(rng: random.Random, table: dict) -> str:
    return rng.choices(list(table), weights=list(table.values()))[0]


def make_sentence(rng: random.Random) -> str:
    subject = pick(rng, SUBJECTS)
    article = "The" if rng.random() < 0.8 else "A"
    adjective = rng.choice(ADJECTIVES) + " " if rng.random() < 0.25 else ""
    verb = pick(rng, VERBS)
    prep = pick(rng, PREPOSITIONS)
    places = PLACES_ON[subject] if prep == "on" else PLACES_UNDER if prep == "under" else PLACES_NEAR
    return f"{article} {adjective}{subject} {verb} {prep} the {pick(rng, places)}."


def collect_raw_documents(n_docs: int = 2000) -> list[str]:
    """Stand-in for a web crawl: good documents mixed with what a crawl really brings back."""
    rng = random.Random(SEED)
    docs = ["\n".join(make_sentence(rng) for _ in range(rng.randint(4, 8))) for _ in range(n_docs)]
    raw = []
    for d in docs:
        if rng.random() < 0.15:                      # left-over mark-up
            d = "<p>" + d.replace("\n", "</p>\n<p>") + "</p>"
        if rng.random() < 0.10:                      # stray whitespace
            d = "  " + d.replace(" the ", "  the ") + " \n\n"
        raw.append(d)
    raw += rng.sample(raw, 180)                      # the same page crawled twice
    raw += ["Click here to subscribe!!! Accept all cookies."] * 60     # boilerplate
    raw += [rng.choice(["The cat", "404", "", "The dog sat on"]) for _ in range(40)]  # fragments
    rng.shuffle(raw)
    return raw


def clean(doc: str) -> str:
    doc = re.sub(r"<[^>]+>", "", doc)                # strip mark-up
    doc = re.sub(r"[ \t]+", " ", doc)                # collapse runs of spaces
    return "\n".join(line.strip() for line in doc.splitlines() if line.strip())


def keep(doc: str) -> bool:
    """A (very) simple quality filter: long enough, and not boilerplate."""
    return doc.count("\n") >= 2 and "cookies" not in doc


heading("1. Data: collect -> clean -> deduplicate -> filter   (a toy corpus)")
raw_docs = collect_raw_documents()
cleaned = [clean(d) for d in raw_docs]
deduplicated = list(dict.fromkeys(cleaned))          # keeps the first copy of every document
documents = [d for d in deduplicated if keep(d)]
print(f"  raw documents collected        {len(raw_docs):6,d}")
print(f"  after cleaning (same count)    {len(cleaned):6,d}")
print(f"  after removing duplicates      {len(deduplicated):6,d}")
print(f"  after the quality filter       {len(documents):6,d}")
print("\n  one raw document:\n    " + repr(next(d for d in raw_docs if d.startswith("<p>"))[:110]) + " ...")
print("  one cleaned document:\n    " + documents[0].replace("\n", "\n    "))
EXPORT["data"] = {"raw": len(raw_docs), "dedup": len(deduplicated), "kept": len(documents)}

# =============================================================================
# 2. Tokenization: the corpus becomes one long stream of token ids
# =============================================================================
heading("2. Tokenization: the corpus becomes ONE long stream of token ids")


def tokenize(docs: list[str]) -> torch.Tensor:
    ids: list[int] = []
    for d in docs:
        ids += enc.encode(d + "\n") + [END_OF_TEXT]  # <|endoftext|> marks the document boundary
    return torch.tensor(ids, dtype=torch.long)


n_val_docs = len(documents) // 10                    # hold back 10% of the DOCUMENTS for validation
train_ids = tokenize(documents[:-n_val_docs])
val_ids = tokenize(documents[-n_val_docs:])
print(f"  training stream     {len(train_ids):7,d} token ids   ({len(documents) - n_val_docs:,d} documents)")
print(f"  validation stream   {len(val_ids):7,d} token ids   ({n_val_docs:,d} documents the model never trains on)")
print(f"  distinct tokens used: {len(set(train_ids.tolist()))} of the tokenizer's {VOCAB:,d}")
print(f"  the stream starts:  {train_ids[:16].tolist()}")
print(f"                      {show(train_ids[:16])}")
EXPORT["tokens"] = {"train": len(train_ids), "val": len(val_ids), "distinct": len(set(train_ids.tolist())),
                    "head": train_ids[:16].tolist()}

# =============================================================================
# 3. Inputs and targets: the same sequence, shifted by one position
# =============================================================================
heading("3. Inputs and targets: the targets are the inputs shifted by one")
sentence = enc.encode("The cat sat on the mat")
x_course = sentence[:-1]                             # everything except the last token
y_course = sentence[1:]                              # everything except the first token
print(f"  'The cat sat on the mat' -> {sentence}")
print(f"  inputs   x = {x_course}    {show(x_course)}")
print(f"  targets  y = {y_course}   {show(y_course)}")
print(f"\n  one sequence of T = {len(x_course)} tokens is {len(x_course)} training examples:")
for t in range(len(x_course)):
    print(f"    position {t + 1}: the model sees {show(x_course[:t + 1]):42s} -> must predict {show([y_course[t]])}")
assert x_course == [464, 3797, 3332, 319, 262] and y_course == [3797, 3332, 319, 262, 2603]

CONTEXT = 32          # context length T: tokens per training sequence
BATCH = 32            # batch size B: sequences per batch


def get_batch(ids: torch.Tensor, batch_size: int, generator: torch.Generator):
    """Cut `batch_size` random windows of CONTEXT tokens out of the stream."""
    starts = torch.randint(len(ids) - CONTEXT - 1, (batch_size,), generator=generator)
    x = torch.stack([ids[s: s + CONTEXT] for s in starts])            # (B, T)
    y = torch.stack([ids[s + 1: s + CONTEXT + 1] for s in starts])    # (B, T)  — shifted by one
    return x, y


batch_rng = torch.Generator().manual_seed(SEED)
xb, yb = get_batch(train_ids, BATCH, batch_rng)
print(f"\n  a batch cut from the stream:  x {tuple(xb.shape)}   y {tuple(yb.shape)}   (B = {BATCH}, T = {CONTEXT})")
print(f"    x[0, :8] = {xb[0, :8].tolist()}   {show(xb[0, :8])}")
print(f"    y[0, :8] = {yb[0, :8].tolist()}   {show(yb[0, :8])}")
assert torch.equal(xb[:, 1:], yb[:, :-1])            # y really is x moved one step to the left


# =============================================================================
# 4. The model: a small pre-norm, decoder-only transformer
# =============================================================================
class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with the causal mask (Episodes 9 and 10)."""

    def __init__(self, d_model: int, n_heads: int, context: int):
        super().__init__()
        self.n_heads = n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)       # W_Q, W_K and W_V in one matrix
        self.proj = nn.Linear(d_model, d_model)
        self.register_buffer("mask", torch.tril(torch.ones(context, context)).bool(), persistent=False)

    def forward(self, x):                                # x: (B, T, d_model)
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=-1)
        heads = lambda t: t.view(B, T, self.n_heads, D // self.n_heads).transpose(1, 2)   # (B, heads, T, d_head)
        q, k, v = heads(q), heads(k), heads(v)
        scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])          # (B, heads, T, T)
        scores = scores.masked_fill(~self.mask[:T, :T], float("-inf"))     # no looking at later tokens
        weights = torch.softmax(scores, dim=-1)
        out = (weights @ v).transpose(1, 2).reshape(B, T, D)               # heads joined again
        return self.proj(out)


class Block(nn.Module):
    """x = x + Attention(Norm(x));  x = x + FeedForward(Norm(x))"""

    def __init__(self, d_model: int, n_heads: int, context: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, context)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))                 # residual connection around attention
        x = x + self.ff(self.norm2(x))                   # residual connection around the feed-forward net
        return x


class TinyGPT(nn.Module):
    def __init__(self, vocab: int, context: int, d_model: int, n_layers: int, n_heads: int):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d_model)      # token embedding table  (vocab, d_model)
        self.pos_emb = nn.Embedding(context, d_model)    # learned positions      (context, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, context) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)                # final norm
        self.unembed = nn.Linear(d_model, vocab, bias=False)   # vocabulary projection -> logits
        self.unembed.weight = self.tok_emb.weight        # weight tying, as in GPT-2 (Episode 11)
        for m in self.modules():                         # GPT-2 style initialisation: small random numbers
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, ids):                              # ids: (B, T) integers
        T = ids.shape[1]
        x = self.tok_emb(ids) + self.pos_emb(torch.arange(T))   # (B, T, d_model)
        for block in self.blocks:
            x = block(x)                                 # (B, T, d_model)
        return self.unembed(self.norm(x))                # (B, T, vocab) logits


def loss_fn(logits, targets):
    """Cross-entropy at every position, averaged over all B x T positions."""
    B, T, V = logits.shape
    return F.cross_entropy(logits.view(B * T, V), targets.view(B * T))


CONFIG = dict(vocab=VOCAB, context=CONTEXT, d_model=128, n_layers=3, n_heads=4)

heading("4. The model: a small pre-norm, decoder-only transformer")
model = TinyGPT(**CONFIG)
n_params = sum(p.numel() for p in model.parameters())
print(f"  {CONFIG}")
print(f"  parameters: {n_params:,d}")
for name, p in list(model.named_parameters())[:6]:
    print(f"    {name:26s} {str(tuple(p.shape)):14s} {p.numel():>10,d}")
print("    ...")
EXPORT["model"] = {**CONFIG, "params": n_params}

# =============================================================================
# 5. Sanity check: a freshly initialised model is (almost) uniform
# =============================================================================
heading("5. Sanity check: a fresh model's loss is about ln(vocabulary size)")
eval_rng = torch.Generator().manual_seed(1)
EVAL_BATCHES = {"train": [get_batch(train_ids, BATCH, eval_rng) for _ in range(8)],
                "val": [get_batch(val_ids, BATCH, eval_rng) for _ in range(8)]}   # fixed, so results are comparable


@torch.no_grad()
def evaluate(m: nn.Module, split: str) -> float:
    return sum(loss_fn(m(x), y).item() for x, y in EVAL_BATCHES[split]) / len(EVAL_BATCHES[split])


course_x = torch.tensor([x_course])                      # (1, 5)
course_y = torch.tensor([y_course])


@torch.no_grad()
def course_report(m: nn.Module):
    """Per-position loss on the course sentence, and the distribution after 'The cat sat on the'."""
    logits = m(course_x)                                 # (1, 5, vocab)
    per_position = F.cross_entropy(logits[0], course_y[0], reduction="none")
    probs = torch.softmax(logits[0, -1], dim=-1)         # prediction at the LAST position
    return per_position.tolist(), probs


init_loss = evaluate(model, "val")
init_pos_loss, init_probs = course_report(model)
print(f"  ln({VOCAB:,d})            = {math.log(VOCAB):.4f}   <- the loss of a model that finds every token equally likely")
print(f"  measured initial loss  = {init_loss:.4f}")
print(f"  perplexity = e^loss    = {math.exp(init_loss):,.0f}   (as unsure as a fair choice among that many tokens)")
print(f"  course sentence, loss at each of the 5 positions: {[round(v, 2) for v in init_pos_loss]}"
      f"   mean {sum(init_pos_loss) / 5:.2f}")
print(f"  p(' mat' | 'The cat sat on the') = {init_probs[2603].item():.6f}    (uniform would be {1 / VOCAB:.6f})")
EXPORT["init"] = {"ln_vocab": math.log(VOCAB), "loss": init_loss, "ppl": math.exp(init_loss),
                  "pos_loss": init_pos_loss, "p_mat": init_probs[2603].item()}

# =============================================================================
# 6. One training iteration, spelled out
# =============================================================================
heading("6. One training iteration: forward -> logits -> loss -> backward -> update")


def make_optimizer(m: nn.Module, lr: float) -> torch.optim.AdamW:
    """AdamW; weight decay on the weight matrices only (not on biases or norm parameters)."""
    matrices = [p for p in m.parameters() if p.dim() >= 2]
    others = [p for p in m.parameters() if p.dim() < 2]
    return torch.optim.AdamW([{"params": matrices, "weight_decay": 0.1},
                              {"params": others, "weight_decay": 0.0}], lr=lr, betas=(0.9, 0.95))


demo = TinyGPT(**CONFIG)
demo.load_state_dict(model.state_dict())                 # a copy, so the demonstration does not disturb the run
demo_opt = make_optimizer(demo, lr=1e-3)

print(f"  input ids     x       {tuple(xb.shape)}")
print(f"  target ids    y       {tuple(yb.shape)}")
logits = demo(xb)                                        # FORWARD PASS
print(f"  logits                {tuple(logits.shape)}   = {logits.numel():,d} numbers")
loss = loss_fn(logits, yb)                               # LOSS
print(f"  loss (one number)     {loss.item():.4f}      averaged over {BATCH} x {CONTEXT} = {BATCH * CONTEXT:,d} predictions")

# the same number by hand: softmax, pick the probability of the correct token, -ln, average
p_correct = torch.softmax(logits, dim=-1).gather(-1, yb.unsqueeze(-1)).squeeze(-1)   # (B, T)
print(f"  by hand: mean of -ln p(correct token) = {(-p_correct.log()).mean().item():.4f}")

# every position only sees the tokens up to and including itself (the causal mask):
x_changed = xb.clone()
x_changed[:, -1] = 0                                     # replace the LAST token of every sequence
same = torch.allclose(demo(x_changed)[:, :-1], logits[:, :-1], atol=1e-5)
print(f"  changing the last input token leaves the logits at all earlier positions unchanged: {same}")

demo_opt.zero_grad()
loss.backward()                                          # BACKWARD PASS: a gradient for every parameter
print("\n  gradients (same shape as the parameter they belong to):")
for name in ["unembed.weight", "blocks.2.ff.2.weight", "blocks.0.attn.qkv.weight", "pos_emb.weight"]:
    p = dict(demo.named_parameters()).get(name, demo.tok_emb.weight)
    label = "tok_emb / unembed (tied)" if name == "unembed.weight" else name
    print(f"    {label:26s} {str(tuple(p.grad.shape)):14s} |gradient| = {p.grad.norm().item():.4f}")
grad_norm = clip_grad_norm_(demo.parameters(), max_norm=1.0)   # GRADIENT CLIPPING
clipped = math.sqrt(sum(p.grad.pow(2).sum().item() for p in demo.parameters()))
print(f"  length of the whole gradient: {grad_norm.item():.4f}  -> after clipping to at most 1.0: {clipped:.4f}")
before = demo.blocks[0].ff[0].weight[0, 0].item()
demo_opt.step()                                          # UPDATE: AdamW changes every parameter
after = demo.blocks[0].ff[0].weight[0, 0].item()
print(f"  one weight, before and after the update: {before:+.6f} -> {after:+.6f}")
with torch.no_grad():
    loss_after = loss_fn(demo(xb), yb).item()
print(f"  loss on the same batch after ONE update: {loss.item():.4f} -> {loss_after:.4f}")
EXPORT["iteration"] = {"B": BATCH, "T": CONTEXT, "logit_count": logits.numel(), "loss": loss.item(),
                       "loss_after": loss_after, "grad_norm": grad_norm.item(), "w_before": before, "w_after": after}

# =============================================================================
# 7. The learning-rate schedule: warm-up, then cosine decay
# =============================================================================
STEPS = 1000
WARMUP = 100
LR_MAX = 2e-3
LR_MIN = 2e-4


def learning_rate(step: int) -> float:
    if step < WARMUP:                                    # warm-up: climb linearly from almost zero
        return LR_MAX * (step + 1) / WARMUP
    progress = (step - WARMUP) / (STEPS - WARMUP)        # 0 -> 1 over the rest of training
    return LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (1 + math.cos(math.pi * progress))   # cosine decay


heading("7. Learning-rate schedule: linear warm-up, then cosine decay")
for st in [0, 24, 49, 99, 100, 324, 549, 774, 999]:
    print(f"  step {st + 1:5d}   learning rate = {learning_rate(st):.6f}")
EXPORT["schedule"] = {"steps": STEPS, "warmup": WARMUP, "lr_max": LR_MAX, "lr_min": LR_MIN,
                      "lr": [round(learning_rate(i), 7) for i in range(STEPS)]}

# =============================================================================
# 8. Gradient accumulation: several small batches, one update
# =============================================================================
heading("8. Gradient accumulation: 4 batches of 8 = 1 batch of 32")
probe = TinyGPT(**CONFIG)
probe.load_state_dict(model.state_dict())
probe.zero_grad()
loss_fn(probe(xb), yb).backward()                        # (a) all 32 sequences at once
big = [p.grad.clone() for p in probe.parameters()]

ACCUMULATE = 4
probe.zero_grad()
for i in range(ACCUMULATE):                              # (b) 4 micro-batches of 8, gradients ADD UP in .grad
    xs, ys = xb[i * 8:(i + 1) * 8], yb[i * 8:(i + 1) * 8]
    micro_loss = loss_fn(probe(xs), ys) / ACCUMULATE     # divide, so the sum is the average
    micro_loss.backward()                                # no zero_grad() in between!
    print(f"  micro-batch {i + 1}: loss {micro_loss.item() * ACCUMULATE:.4f}   (gradient added, no update yet)")
largest = max((a - p.grad).abs().max().item() for a, p in zip(big, probe.parameters()))
biggest_entry = max(a.abs().max().item() for a in big)
print(f"  largest difference between the accumulated gradient and the big-batch gradient: {largest:.1e}")
print(f"  (the largest gradient entry itself is {biggest_entry:.1e}) -> the two are the same, up to rounding")
print("  only now would we call optimizer.step(): one update, as if the batch had been 32")
EXPORT["accumulation"] = {"largest_diff": largest, "largest_entry": biggest_entry}

# =============================================================================
# 9. The training run
# =============================================================================
heading(f"9. Training run: {STEPS:,d} iterations of AdamW, batch {BATCH} x {CONTEXT} tokens")


def set_lr(opt: torch.optim.Optimizer, lr: float) -> None:
    for group in opt.param_groups:
        group["lr"] = lr


MAT = enc.encode(" mat")[0]                              # 2603
optimizer = make_optimizer(model, lr=LR_MAX)
EVAL_EVERY = 50
step_losses, grad_norms = [], []
evals = [{"step": 0, "train": evaluate(model, "train"), "val": init_loss, "p_mat": init_probs[MAT].item()}]
print(f"  {'step':>6s} {'lr':>9s} {'train loss':>11s} {'val loss':>9s} {'val perplexity':>15s} {'p( mat | The cat sat on the)':>30s}")
print(f"  {0:6d} {'':>9s} {evals[0]['train']:11.4f} {evals[0]['val']:9.4f} {math.exp(evals[0]['val']):15,.2f} {evals[0]['p_mat']:30.5f}")
t0 = time.time()
for step in range(STEPS):
    set_lr(optimizer, learning_rate(step))
    x, y = get_batch(train_ids, BATCH, batch_rng)
    logits = model(x)             # forward pass
    loss = loss_fn(logits, y)     # cross-entropy
    optimizer.zero_grad()         # clear old gradients
    loss.backward()               # backward pass
    norm = clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()              # AdamW update
    step_losses.append(loss.item())
    grad_norms.append(norm.item())
    if (step + 1) % EVAL_EVERY == 0:
        e = {"step": step + 1, "train": evaluate(model, "train"), "val": evaluate(model, "val"),
             "p_mat": course_report(model)[1][MAT].item()}
        evals.append(e)
        print(f"  {e['step']:6d} {learning_rate(step):9.6f} {e['train']:11.4f} {e['val']:9.4f}"
              f" {math.exp(e['val']):15.2f} {e['p_mat']:30.3f}")
seconds = time.time() - t0
tokens_seen = STEPS * BATCH * CONTEXT
print(f"  {seconds:.0f} s on a CPU; {tokens_seen:,d} token predictions scored"
      f" = about {tokens_seen / len(train_ids):.0f} passes over the training stream")
print(f"  loss per batch at steps 1-5: {[round(v, 2) for v in step_losses[:5]]}")
print(f"  loss per batch at steps 10, 25, 50, 100: {[round(step_losses[i - 1], 2) for i in (10, 25, 50, 100)]}")
print(f"  steps where the gradient was longer than 1 and got clipped: {sum(n > 1 for n in grad_norms)} of {STEPS}")
final = evals[-1]
print(f"  final: training loss {final['train']:.4f}, validation loss {final['val']:.4f},"
      f" validation perplexity {math.exp(final['val']):.2f}")
EXPORT["run"] = {"step_losses": [round(v, 4) for v in step_losses], "grad_norms": [round(v, 4) for v in grad_norms],
                 "evals": evals, "tokens_seen": tokens_seen, "passes": tokens_seen / len(train_ids),
                 "clipped_steps": sum(n > 1 for n in grad_norms), "seconds": seconds}

# -----------------------------------------------------------------------------
# 9b. The same model on a tiny slice of the data: overfitting
# -----------------------------------------------------------------------------
SLICE = 2000
SLICE_STEPS = 400
print(f"\n  9b. the same model, trained on only the first {SLICE:,d} tokens of the stream ({SLICE / len(train_ids):.1%} of the data):")
small_ids = train_ids[:SLICE]
small_model = TinyGPT(**CONFIG)
small_opt = make_optimizer(small_model, lr=LR_MAX)
small_rng = torch.Generator().manual_seed(SEED)
slice_rng = torch.Generator().manual_seed(2)
slice_batches = [get_batch(small_ids, BATCH, slice_rng) for _ in range(8)]   # the text it trains on


@torch.no_grad()
def slice_loss(m: nn.Module) -> float:
    return sum(loss_fn(m(x), y).item() for x, y in slice_batches) / len(slice_batches)


over = [{"step": 0, "train": slice_loss(small_model), "val": evaluate(small_model, "val")}]
print(f"  {'step':>6s} {'train loss':>11s} {'val loss':>9s}")
for step in range(SLICE_STEPS):
    set_lr(small_opt, LR_MAX * min(1.0, (step + 1) / WARMUP))
    x, y = get_batch(small_ids, BATCH, small_rng)
    loss = loss_fn(small_model(x), y)
    small_opt.zero_grad()
    loss.backward()
    clip_grad_norm_(small_model.parameters(), 1.0)
    small_opt.step()
    if (step + 1) % 25 == 0:
        over.append({"step": step + 1, "train": slice_loss(small_model), "val": evaluate(small_model, "val")})
        if (step + 1) % 50 == 0:
            print(f"  {step + 1:6d} {over[-1]['train']:11.4f} {over[-1]['val']:9.4f}")
best = min(over, key=lambda e: e["val"])
print(f"  validation loss was lowest at step {best['step']} ({best['val']:.4f}) and then ROSE to {over[-1]['val']:.4f},")
print(f"  while the training loss kept falling to {over[-1]['train']:.4f}: the model is memorising its {SLICE:,d} tokens")
EXPORT["overfit"] = {"slice": SLICE, "evals": over, "best_step": best["step"], "best_val": best["val"]}

# =============================================================================
# 10. What did it learn?
# =============================================================================
heading("10. What it learned: nobody wrote a rule — the statistics of the text did")
final_pos_loss, final_probs = course_report(model)
print("  loss at each position of 'The cat sat on the' -> ' cat sat on the mat':")
print(f"    before training: {[round(v, 2) for v in init_pos_loss]}   mean {sum(init_pos_loss) / 5:.2f}")
print(f"    after training:  {[round(v, 2) for v in final_pos_loss]}   mean {sum(final_pos_loss) / 5:.2f}")

# how often each place really follows "The cat sat on the" in the training text
train_text = "\n".join(documents[:-n_val_docs])
followers = re.findall(r"^The cat sat on the (\w+)\.", train_text, flags=re.M)
counts = {w: followers.count(w) for w in PLACES_ON["cat"]}
print(f"\n  'The cat sat on the ...' occurs {len(followers)} times in the training text. What follows:")
print(f"    {'next token':12s} {'in the data':>12s} {'model before':>13s} {'model after':>12s}")
table = []
for word in PLACES_ON["cat"]:
    tid = enc.encode(" " + word)[0]
    row = {"token": " " + word, "data": counts[word] / len(followers),
           "before": init_probs[tid].item(), "after": final_probs[tid].item()}
    table.append(row)
    print(f"    {repr(row['token']):12s} {row['data']:12.3f} {row['before']:13.6f} {row['after']:12.3f}")
top = torch.topk(final_probs, 5)
print("  the model's five most probable next tokens: "
      + ", ".join(f"{enc.decode([i])!r} {p:.3f}" for p, i in zip(top.values.tolist(), top.indices.tolist())))
# the same words, a different subject: the prediction depends on a token four positions back
bird_followers = re.findall(r"^The bird sat on the (\w+)\.", train_text, flags=re.M)
bird_probs = torch.softmax(model(torch.tensor([enc.encode("The bird sat on the")]))[0, -1], dim=-1)
print(f"\n  change one word: 'The bird sat on the ...' ({len(bird_followers)} times in the training text)")
bird_table = []
for word in ["roof", "fence", "branch", "mat"]:
    tid = enc.encode(" " + word)[0]
    row = {"token": " " + word, "data": bird_followers.count(word) / len(bird_followers), "after": bird_probs[tid].item()}
    bird_table.append(row)
    print(f"    {repr(row['token']):12s} {row['data']:12.3f} {'':>13s} {row['after']:12.3f}")
EXPORT["learned"] = {"pos_loss_before": init_pos_loss, "pos_loss_after": final_pos_loss, "count": len(followers),
                     "table": table, "bird": bird_table, "bird_count": len(bird_followers)}

# =============================================================================
# 11. Checkpoint: save and reload
# =============================================================================
heading("11. Checkpoint: the parameters AND the optimizer state")
with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, f"checkpoint_step_{STEPS}.pt")
    torch.save({"step": STEPS, "config": CONFIG,
                "model": model.state_dict(),             # every parameter
                "optimizer": optimizer.state_dict()},    # AdamW's running averages m and v, per parameter
               path)
    size_mb = os.path.getsize(path) / 1e6
    checkpoint = torch.load(path)
restored = TinyGPT(**checkpoint["config"])
restored.load_state_dict(checkpoint["model"])
restored_opt = make_optimizer(restored, lr=LR_MIN)
restored_opt.load_state_dict(checkpoint["optimizer"])
print(f"  saved step {checkpoint['step']:,d}: {size_mb:.1f} MB on disk"
      f" ({n_params:,d} parameters x 4 bytes, plus two AdamW averages for each)")
print(f"  validation loss of the model in memory:  {evaluate(model, 'val'):.6f}")
print(f"  validation loss of the reloaded model:   {evaluate(restored, 'val'):.6f}   <- identical: training can resume here")
EXPORT["checkpoint"] = {"mb": size_mb}

# =============================================================================
# 12. What is a parameter? Parameters vs. neurons
# =============================================================================
heading("12. Parameters are connection strengths, not neurons")
n_in, n_out = 4, 3
layer = nn.Linear(n_in, n_out)
print(f"  a layer with {n_in} inputs and {n_out} neurons: weight matrix {tuple(layer.weight.shape)} ="
      f" {layer.weight.numel()} weights, + {layer.bias.numel()} biases = "
      f"{layer.weight.numel() + layer.bias.numel()} parameters for {n_out} neurons")

# GPT-2 small (Radford et al., 2019), counted from its configuration
V, CTX, D, LAYERS, FF = 50257, 1024, 768, 12, 3072
gpt2 = {
    "token embedding table (shared with the output projection)": V * D,
    "position embedding table": CTX * D,
    "attention, per block (Q, K, V and output matrices + biases)": (D * 3 * D + 3 * D) + (D * D + D),
    "feed-forward, per block (two matrices + biases)": (D * FF + FF) + (FF * D + D),
    "two layer norms, per block": 2 * 2 * D,
    "final layer norm": 2 * D,
}
per_block = sum(v for k, v in gpt2.items() if "per block" in k)
total = gpt2["token embedding table (shared with the output projection)"] + gpt2["position embedding table"] \
    + LAYERS * per_block + gpt2["final layer norm"]
print("\n  GPT-2 small:")
for k, v in gpt2.items():
    print(f"    {k:62s} {v:>12,d}")
print(f"    {'12 blocks x ' + format(per_block, ',d'):62s} {LAYERS * per_block:>12,d}")
print(f"    {'TOTAL parameters':62s} {total:>12,d}")
assert total == 124_439_808
ff_units = LAYERS * FF
one_matrix = D * FF
print(f"\n  hidden units ('neurons') in all its feed-forward layers: {LAYERS} x {FF:,d} = {ff_units:,d}")
print(f"  weights in ONE feed-forward matrix: {D} x {FF:,d} = {one_matrix:,d}")
print(f"  parameters per feed-forward hidden unit, over the whole model: about {total / ff_units:,.0f}")
ours_units = CONFIG["n_layers"] * 4 * CONFIG["d_model"]
print(f"  our small model: {n_params:,d} parameters, {ours_units} feed-forward hidden units")
EXPORT["gpt2"] = {"total": total, "ff_units": ff_units, "one_matrix": one_matrix, "per_block": per_block,
                  "ratio": total / ff_units, "ours_units": ours_units}

if "--export" in sys.argv:
    out = sys.argv[sys.argv.index("--export") + 1]
    with open(out, "w") as f:
        json.dump(EXPORT, f)
    print(f"\nexported the animation arrays to {out}")
