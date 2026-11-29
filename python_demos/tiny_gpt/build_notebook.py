"""
Builds notebooks/ep15_tiny_gpt.ipynb with nbformat, executes it with nbclient
(kernel "python3" of the project virtualenv) and saves it with its outputs.

Run from the project root:
    .venv/bin/python python_demos/tiny_gpt/build_notebook.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "notebooks" / "ep15_tiny_gpt.ipynb"

cells: list = []
md = lambda s: cells.append(new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(new_code_cell(s.strip("\n")))

md(r"""
# Episode 15 — Build a tiny GPT from scratch

This notebook walks through `python_demos/tiny_gpt/`: a complete, character-level, GPT-style
language model in plain PyTorch. Every component of the course appears as a few lines of code.

```
text → token ids → token + position embeddings
     → 4 × [ LayerNorm → multi-head causal self-attention → + residual
             LayerNorm → feed-forward                     → + residual ]
     → final LayerNorm → output projection → logits → cross-entropy loss / sampling
```

Contents

1. The data and the tokenizer
2. Inputs and targets: the same text, shifted by one
3. The model, piece by piece (with the real source code)
4. Tensor shapes through the forward pass, and the parameter count
5. Before training: the loss is about $\ln(\text{vocabulary size})$
6. A short training run (300 steps)
7. Generation: temperature and top-k
8. Autograd is the chain rule: the gradient at the logits, by hand
9. The fully trained model from `train.py`

The training in section 6 is deliberately short so the notebook runs in well under a minute.
The full run (5,000 steps) is `python_demos/tiny_gpt/train.py`.
""")

code(r"""
import inspect
import json
import math
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

TINY = Path.cwd().parent / "python_demos" / "tiny_gpt"      # the notebook runs from notebooks/
sys.path.insert(0, str(TINY))

from model import (Block, CausalSelfAttention, CharTokenizer, FeedForward, GPTConfig, LayerNorm,
                   TinyGPT, count_parameters, trace_forward)
from train import get_batch, load_data, pick_device

device = pick_device()
torch.manual_seed(0)
print("PyTorch", torch.__version__, "· device:", device)
""")

md(r"""
## 1. The data and the tokenizer

The training text is "tiny Shakespeare": about a megabyte of plays. The tokenizer is the simplest
possible one (Episode 8): **every distinct character is one token**.
""")

code(r"""
text, tokenizer, train_data, val_data = load_data()
print(f"{len(text):,} characters\n")
print(text[:200])
""")

code(r"""
print(inspect.getsource(CharTokenizer))
""")

code(r"""
print("vocabulary size:", tokenizer.vocab_size)
print("the vocabulary :", repr("".join(tokenizer.chars)))
ids = tokenizer.encode("First Citizen")
print("\nencode('First Citizen') =", ids)
print("decode(...)             =", repr(tokenizer.decode(ids)))
assert tokenizer.decode(ids) == "First Citizen"
print(f"\ntraining tokens: {len(train_data):,}    validation tokens: {len(val_data):,}")
""")

md(r"""
## 2. Inputs and targets: the same text, shifted by one

The model reads a chunk of text and, **at every position**, must predict the character that comes
next (Episode 12). So the targets are simply the inputs shifted one place to the left.
""")

code(r"""
x, y = train_data[:16], train_data[1:17]
print("inputs :", repr(tokenizer.decode(x.tolist())))
print("targets:", repr(tokenizer.decode(y.tolist())))
print()
for t in range(6):
    print(f"  after reading {tokenizer.decode(x[:t + 1].tolist())!r:<10} the target is {tokenizer.decode([y[t].item()])!r}")

print("\n" + inspect.getsource(get_batch))
xb, yb = get_batch(train_data, batch_size=64, context=128, device="cpu")
print("one batch:  inputs", tuple(xb.shape), " targets", tuple(yb.shape), " (B, T)")
""")

md(r"""
## 3. The model, piece by piece

### Layer normalization (Episode 10)
Each token's vector is shifted and scaled to mean 0 and variance 1, then rescaled by two learned vectors.
""")

code(r"""
print(inspect.getsource(LayerNorm))
ln = LayerNorm(128)
v = torch.randn(2, 5, 128) * 7 + 3            # vectors with mean about 3 and spread about 7
out = ln(v)
print(f"before: mean {v[0, 0].mean():+.3f}, std {v[0, 0].std(unbiased=False):.3f}"
      f"     after: mean {out[0, 0].mean():+.3f}, std {out[0, 0].std(unbiased=False):.3f}")
""")

md(r"""
### Multi-head causal self-attention (Episodes 9 and 10)

$$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + \text{mask}\right) V$$

Three learned matrices turn every token vector into a query, a key and a value. The vectors are cut
into `n_heads` pieces (the heads). Scores above the diagonal — a token looking at a *later* token —
are set to $-\infty$, so the softmax gives them weight exactly 0.
""")

code(r"""
print(inspect.getsource(CausalSelfAttention))
""")

code(r"""
cfg = GPTConfig(vocab_size=tokenizer.vocab_size)
attn = CausalSelfAttention(cfg)
h = torch.randn(1, 8, cfg.d_model)                     # 8 token vectors
with torch.no_grad():
    q, k = attn.split_heads(attn.W_Q(h)), attn.split_heads(attn.W_K(h))
    scores = q @ k.transpose(-2, -1) / math.sqrt(attn.d_head)
    scores = scores.masked_fill(attn.mask[:8, :8] == 0, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
print("q:", tuple(q.shape), " scores:", tuple(scores.shape), " output:", tuple(attn(h).shape))
torch.set_printoptions(precision=2, sci_mode=False, linewidth=120)
print("\nattention weights of head 1 (random weights): zero above the diagonal, rows sum to 1")
print(weights[0, 0])

fig, ax = plt.subplots(figsize=(3.6, 3.6))
ax.imshow(weights[0, 0], cmap="viridis")
ax.set_xlabel("looked at"); ax.set_ylabel("looking"); ax.set_title("causal attention weights")
plt.show()
""")

md(r"""
### Feed-forward network and the block (Episode 10)

The block is the pre-norm arrangement used throughout the course:
`x = x + Attention(Norm(x))`, then `x = x + FeedForward(Norm(x))`.
""")

code(r"""
print(inspect.getsource(FeedForward))
print(inspect.getsource(Block))
""")

md(r"""
### The whole model (Episode 11), its loss (Episodes 5, 12) and generation (Episode 13)
""")

code(r"""
print(inspect.getsource(TinyGPT))
""")

md(r"""
## 4. Tensor shapes through the forward pass, and the parameter count

`trace_forward` runs the forward pass in slow motion, calling the model's own layers one at a time,
and checks at the end that it gets exactly the same logits as `model(idx)`.
""")

code(r"""
torch.manual_seed(1337)
model = TinyGPT(cfg).to(device)
xb, yb = get_batch(train_data, 64, cfg.context, device)
rows = trace_forward(model, xb)
""")

code(r"""
params = count_parameters(model)
for name, count in params.items():
    print(f"{name:<28} {count:>9,}")
assert params["total"] == 824_832
""")

md(r"""
## 5. Before training: the loss is about $\ln(\text{vocabulary size})$

With random weights the model spreads its probability almost evenly over the 65 characters, so the
probability of the correct one is about $1/65$ and the cross-entropy loss is about
$-\ln(1/65) = \ln 65$.
""")

code(r"""
logits, loss = model(xb, yb)
print("logits:", tuple(logits.shape))
print(f"loss with random weights: {loss.item():.4f}       ln(65) = {math.log(65):.4f}")

@torch.no_grad()
def write(model, prompt="\n", n=200, temperature=0.8, top_k=None, seed=0):
    torch.manual_seed(seed)
    idx = torch.tensor([tokenizer.encode(prompt)], device=device)
    return tokenizer.decode(model.generate(idx, n, temperature=temperature, top_k=top_k)[0].tolist())

print("\ntext written by the untrained model:\n" + write(model))
""")

md(r"""
## 6. A short training run

One training step is five lines (Episode 12): get a batch, forward pass and loss, clear the old
gradients, backpropagate, update with AdamW.
""")

code(r"""
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
steps, history = 300, []
t0 = time.time()
for step in range(steps + 1):
    xb, yb = get_batch(train_data, 64, cfg.context, device)
    logits, loss = model(xb, yb)      # forward pass, and the loss
    optimizer.zero_grad()             # forget the previous gradients
    loss.backward()                   # backpropagation
    optimizer.step()                  # AdamW update of every weight
    history.append(loss.item())
    if step % 50 == 0:
        print(f"step {step:>4}   loss {loss.item():.4f}")
print(f"\n{steps} steps in {time.time() - t0:.1f} s on {device}")
assert history[-1] < 2.6 < history[0]
""")

code(r"""
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(history, label="training loss (each batch)")
ax.axhline(math.log(65), color="gray", ls="--", label="ln 65: a uniform guess")
ax.set_xlabel("training step"); ax.set_ylabel("cross-entropy loss"); ax.legend()
plt.show()
print("text after 300 steps:\n" + write(model))
""")

md(r"""
## 7. Generation: temperature and top-k

`TinyGPT.generate` is the autoregressive loop of Episode 13: forward pass → logits of the last
position → divide by the temperature → (optionally keep only the `top_k` best) → softmax → sample →
append → repeat. Here we use the fully trained checkpoint if `train.py` has been run.
""")

code(r"""
ckpt_path = TINY / "results" / "checkpoint.pt"
if ckpt_path.exists():
    ckpt = torch.load(ckpt_path, map_location=device)
    trained = TinyGPT(GPTConfig(**ckpt["config"])).to(device)
    trained.load_state_dict(ckpt["model"])
    print(f"loaded the checkpoint trained for {ckpt['step']:,} steps")
else:
    trained = model
    print("no checkpoint found: using the 300-step model from section 6")
trained.eval()

with torch.no_grad():
    logits, _ = trained(torch.tensor([tokenizer.encode("I am th")], device=device))
last = logits[0, -1].cpu()
top = torch.topk(last, 5).indices
print("\nnext character after 'I am th':")
for T in (0.5, 1.0, 1.5):
    p = torch.softmax(last / T, dim=-1)
    print(f"  temperature {T}: " + "  ".join(f"{tokenizer.decode([i.item()])!r} {p[i]:.3f}" for i in top))
""")

code(r"""
for temperature, top_k in [(0.5, None), (1.0, None), (1.5, None), (1.0, 5)]:
    print(f"--- temperature {temperature}, top_k {top_k} ---")
    print(write(trained, prompt="ROMEO:", n=160, temperature=temperature, top_k=top_k), "\n")
""")

md(r"""
## 8. Autograd is the chain rule: the gradient at the logits, by hand

`loss.backward()` is the backpropagation of Episode 6, applied automatically. The first step
backward can be written in one line. For softmax followed by cross-entropy, averaged over the
$N = B \cdot T$ positions of the batch,

$$\frac{\partial L}{\partial\, \text{logits}} = \frac{\text{softmax}(\text{logits}) - \text{one\_hot}(\text{targets})}{N}$$

— the predicted probabilities minus the correct answer.
""")

code(r"""
m = trained.to("cpu")
xb, yb = get_batch(val_data, 4, 32, "cpu")
B, T = xb.shape
N, V = B * T, tokenizer.vocab_size

logits, loss = m(xb, yb)
logits.retain_grad()                  # keep the gradient of this intermediate tensor
m.zero_grad()
loss.backward()                       # autograd

probs = torch.softmax(logits.detach(), dim=-1)
by_hand = (probs - F.one_hot(yb, V).float()) / N

print("largest difference between the hand formula and autograd:",
      f"{(by_hand - logits.grad).abs().max().item():.2e}  over {by_hand.numel():,} numbers")
assert torch.allclose(by_hand, logits.grad, atol=1e-7)
""")

md(r"""
## 9. The fully trained model from `train.py`

`python_demos/tiny_gpt/train.py` runs 5,000 steps and saves its log in `results/`.
""")

code(r"""
summary_path = TINY / "results" / "summary.json"
if summary_path.exists():
    s = json.loads(summary_path.read_text())
    steps_ = [r["step"] for r in s["log"]]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(steps_, [r["train"] for r in s["log"]], label="training loss")
    ax.plot(steps_, [r["val"] for r in s["log"]], label="validation loss")
    ax.axhline(s["ln_vocab"], color="gray", ls="--", label="ln 65")
    ax.set_xlabel("training step"); ax.set_ylabel("cross-entropy loss"); ax.legend()
    plt.show()
    print(f"parameters: {s['parameters']['total']:,}    device: {s['device']}    training time: {s['training_seconds']} s")
    print(f"loss before training: {s['initial_train_loss']}    after: train {s['final_train_loss']}, validation {s['final_val_loss']}")
    print("\nsample after the last step:\n" + s["samples"][-1]["text"][:400])
else:
    print("run python_demos/tiny_gpt/train.py to produce results/summary.json")
""")

md(r"""
## Things to try

* In section 6, change the learning rate to `1e-2` or `1e-4`, and predict the loss curve before you run it.
* Build a model with `GPTConfig(n_layers=1)` or `GPTConfig(n_heads=1)`. How do the parameter count and the loss after 300 steps change?
* Replace `data/input.txt` with any other long text file and train again: nothing else needs to change.
* In `CausalSelfAttention.forward`, remove the `masked_fill` line and train. The loss falls far below 1 — why is that cheating, and what happens when you generate?
""")

nb = new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python"}

from nbclient import NotebookClient  # noqa: E402

os.environ.setdefault("MPLBACKEND", "module://matplotlib_inline.backend_inline")
client = NotebookClient(nb, kernel_name="python3", timeout=600,
                        resources={"metadata": {"path": str(ROOT / "notebooks")}})
client.execute()

OUT.parent.mkdir(exist_ok=True)
nbformat.write(nb, OUT)
errors = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.get("output_type") == "error"]
n_out = sum(len(c.get("outputs", [])) for c in nb.cells if c.cell_type == "code")
n_img = sum(1 for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if "image/png" in o.get("data", {}))
print(f"wrote {OUT.relative_to(ROOT)}: {len(nb.cells)} cells, {n_out} outputs, {n_img} figures, "
      f"{len(errors)} errors, executed with kernel python3 ({sys.executable})")
assert not errors
