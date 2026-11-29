"""
tiny_gpt/export_for_episode.py — collect every number Episode 15 shows on screen.

Reads the real results of train.py and checks.py, runs the trained model on a few
short prompts, and writes one JSON file that the animation imports:

    episodes/episode_15/scenes/data.json

Nothing in that file is typed by hand, so the picture cannot drift from the code.

    .venv/bin/python python_demos/tiny_gpt/export_for_episode.py
"""
import json
import math
from pathlib import Path

import torch

from generate import load_model
from model import GPTConfig, TinyGPT, trace_forward
from train import BATCH_SIZE, CONTEXT, load_data

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = ROOT / "episodes" / "episode_15" / "scenes" / "data.json"

summary = json.loads((HERE / "results" / "summary.json").read_text())
checks = json.loads((HERE / "results" / "checks.json").read_text())
text, tokenizer, train_data, val_data = load_data()
model, _ = load_model()
cfg = model.cfg

data = {}

# --- tokenizer ---------------------------------------------------------------
example = "First Citizen"
data["tokenizer"] = {
    "chars": tokenizer.chars,
    "vocab_size": tokenizer.vocab_size,
    "characters": len(text),
    "train_tokens": len(train_data),
    "val_tokens": len(val_data),
    "example": example,
    "example_ids": tokenizer.encode(example),
    "decoded": tokenizer.decode(tokenizer.encode(example)),
    "opening": text[:120],
}

# --- inputs and targets: the first 16 characters of the text ----------------
n = 16
data["shift"] = {"x": tokenizer.decode(train_data[:n].tolist()), "y": tokenizer.decode(train_data[1 : n + 1].tolist()),
                 "x_ids": train_data[:n].tolist(), "y_ids": train_data[1 : n + 1].tolist()}

# --- tensor shapes for one training batch ------------------------------------
rows = trace_forward(model, torch.randint(cfg.vocab_size, (BATCH_SIZE, CONTEXT)), verbose=False)
data["trace"] = [{"name": name, "shape": list(shape)} for name, shape in rows]
data["config"] = dict(cfg.__dict__, batch_size=BATCH_SIZE, d_head=cfg.d_model // cfg.n_heads,
                      d_ff=4 * cfg.d_model)

# --- parameters, training log, samples ----------------------------------------
data["parameters"] = summary["parameters"]
blk = model.blocks[0]
count = lambda m: sum(p.numel() for p in m.parameters())
data["parameters_one_block"] = {"attention": count(blk.attn), "feed_forward": count(blk.ff),
                                "layer_norms": count(blk.ln1) + count(blk.ln2)}
data["training"] = dict(summary["training"], device=summary["device"], seconds=summary["training_seconds"],
                        ln_vocab=summary["ln_vocab"], initial_train_loss=summary["initial_train_loss"],
                        initial_val_loss=summary["initial_val_loss"], final_train_loss=summary["final_train_loss"],
                        final_val_loss=summary["final_val_loss"], best_val_loss=summary["best_val_loss"],
                        best_val_step=summary["best_val_step"], final_val_perplexity=summary["final_val_perplexity"],
                        p_correct_uniform=1 / tokenizer.vocab_size,
                        p_correct_final_val=math.exp(-summary["final_val_loss"]),
                        passes_over_data=summary["training"]["characters_seen"] / len(train_data))
data["log"] = summary["log"]
data["samples"] = [{"step": s["step"], "text": s["text"].lstrip("\n")[:330]} for s in summary["samples"]]

# --- gradient check -------------------------------------------------------------
data["checks"] = checks

# --- real attention weights from the trained model (block 1, head 4) ------------
prompt = "the king"
with torch.no_grad():
    idx = torch.tensor([tokenizer.encode(prompt)])
    T = idx.shape[1]
    a = model.blocks[0].attn
    h = model.blocks[0].ln1(model.token_emb(idx) + model.pos_emb(torch.arange(T)))
    q, k = a.split_heads(a.W_Q(h)), a.split_heads(a.W_K(h))
    scores = q @ k.transpose(-2, -1) / math.sqrt(a.d_head)
    masked = scores.masked_fill(a.mask[:T, :T] == 0, float("-inf"))
    weights = torch.softmax(masked, dim=-1)
head = 3
data["attention"] = {"prompt": prompt, "block": 1, "head": head + 1,
                     "scores": [[round(v, 3) for v in r] for r in scores[0, head].tolist()],
                     "weights": [[round(v, 4) for v in r] for r in weights[0, head].tolist()]}

# --- a real next-character distribution, at several temperatures ---------------
prompt = "I am th"
with torch.no_grad():
    logits = model(torch.tensor([tokenizer.encode(prompt)]))[0][0, -1]
top = torch.topk(logits, 6).indices.tolist()
dist = {"prompt": prompt, "chars": [tokenizer.decode([i]) for i in top],
        "logits": [round(logits[i].item(), 3) for i in top], "temperatures": {}}
for t in (0.5, 1.0, 1.5):
    p = torch.softmax(logits / t, dim=-1)
    dist["temperatures"][str(t)] = [round(p[i].item(), 4) for i in top]
kth = torch.topk(logits, 3).values[-1]
p3 = torch.softmax(logits.masked_fill(logits < kth, -math.inf), dim=-1)
dist["top_k_3"] = [round(p3[i].item(), 4) for i in top]
data["next_char"] = dist

# --- how big is the code? --------------------------------------------------------
def code_lines(path, start=None, stop=None):
    """Lines that are neither blank nor only a comment, optionally between two markers."""
    lines = Path(path).read_text().split("\n")
    if start:
        lines = lines[next(i for i, l in enumerate(lines) if l.startswith(start)):]
    if stop:
        lines = lines[: next(i for i, l in enumerate(lines) if l.startswith(stop))]
    return sum(1 for l in lines if l.strip() and not l.strip().startswith("#"))

data["code_lines"] = {
    "model_architecture": code_lines(HERE / "model.py", "class CharTokenizer", "# Tools for looking inside"),
    "model_file": code_lines(HERE / "model.py"),
    "train_file": code_lines(HERE / "train.py"),
    "generate_file": code_lines(HERE / "generate.py"),
}

# --- scale comparison with the course's reference model, GPT-2 small (Episode 11) ---
# the SAME code with GPT-2 small's five hyperparameters (no weight tying, no Q/K/V biases)
big = TinyGPT(GPTConfig(vocab_size=50257, context=1024, d_model=768, n_heads=12, n_layers=12))
big_total = sum(p.numel() for p in big.parameters())
del big
lines = text.split("\n")
data["scale"] = {"tiny_params": summary["parameters"]["total"], "gpt2_small_params": 124_439_808,
                 "ratio_gpt2_small": 124_439_808 / summary["parameters"]["total"],
                 "this_code_with_gpt2_small_config": big_total,
                 "one_layer_params": sum(p.numel() for p in TinyGPT(GPTConfig(n_layers=1)).parameters()),
                 "one_head_params": sum(p.numel() for p in TinyGPT(GPTConfig(n_heads=1)).parameters()),
                 "mean_line_length": sum(len(l) for l in lines) / len(lines)}

# --- layer normalization on two real vectors: what block 1's first layer norm receives ---
kept = {}
ln1 = model.blocks[0].ln1
hook = ln1.register_forward_hook(lambda mod, inp, out: kept.update(before=inp[0], after=out))
with torch.no_grad():
    model(torch.tensor([tokenizer.encode("the king")]))
hook.remove()
data["layernorm"] = {"where": "input of block 1's first layer norm, for the text 'the king'", "shown": 24, "vectors": []}
for position in (0, 7):
    before = kept["before"][0, position]
    normed = (before - before.mean()) / torch.sqrt(before.var(unbiased=False) + ln1.eps)
    data["layernorm"]["vectors"].append({
        "position": position, "char": "the king"[position],
        "before": [round(v, 4) for v in before[:24].tolist()],
        "normalized": [round(v, 4) for v in normed[:24].tolist()],
        "mean_before": before.mean().item(), "std_before": before.std(unbiased=False).item(),
        "mean_normalized": normed.mean().item(), "std_normalized": normed.std(unbiased=False).item(),
    })

# --- text written by generate.py (results/generation_demo.txt) -----------------------
demo = (HERE / "results" / "generation_demo.txt").read_text()
data["generation_demo"] = {}
for part in demo.split("================ ")[1:]:
    header, body = part.split(" ================\n", 1)
    data["generation_demo"][header] = body.rstrip("\n")

# --- code excerpts shown on screen: cut straight from the source files ---------------
def excerpt(path, first_line, n_lines, nth=0):
    """n_lines of `path`, starting at the nth line whose stripped text equals `first_line`; dedented."""
    src = (HERE / path).read_text().split("\n")
    hits = [i for i, l in enumerate(src) if l.strip() == first_line]
    assert len(hits) > nth, (path, first_line)
    chunk = src[hits[nth] : hits[nth] + n_lines]
    indent = min(len(l) - len(l.lstrip()) for l in chunk if l.strip())
    return "\n".join(l[indent:] for l in chunk)

data["code"] = {
    "tokenizer": excerpt("model.py", "class CharTokenizer:", 14),
    "config": excerpt("model.py", "@dataclass", 7),
    "model_init": excerpt("model.py", "self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)", 6),
    "model_forward": excerpt("model.py", "def forward(self, idx, targets=None):", 10),
    "loss": excerpt("model.py", "if targets is None:", 7),
    "loss_core": excerpt("model.py", "# 7. the loss: cross-entropy at every position (Ep. 5, 12)", 5),
    "attn_init": excerpt("model.py", "self.n_heads = cfg.n_heads", 8),
    "mask_init": excerpt("model.py", "# causal mask: 1 on and below the diagonal, 0 above it", 3),
    "split_heads": excerpt("model.py", "def split_heads(self, x):", 5),
    "attn_forward": excerpt("model.py", "def forward(self, x):", 13, nth=0),
    "layernorm_forward": excerpt("model.py", "def forward(self, x):                       # x: (B, T, d_model)", 5),
    "feedforward": excerpt("model.py", "class FeedForward(nn.Module):", 11),
    "block": excerpt("model.py", "class Block(nn.Module):", 12),
    "generate": excerpt("model.py", "@torch.no_grad()", 14),
    "get_batch": excerpt("train.py", "def get_batch(data, batch_size, context, device):", 6),
    "optimizer": excerpt("train.py", "optimizer = torch.optim.AdamW(", 2),
    "train_step": excerpt("train.py", "xb, yb = get_batch(train_data, BATCH_SIZE, CONTEXT, device)", 5),
    "check_autograd": excerpt("checks.py", "logits, loss = model(xb, yb)      # forward pass", 4),
    "check_by_hand": excerpt("checks.py", "probs = torch.softmax(logits.detach(), dim=-1)    # (B, T, V)", 4),
    "check_nudge": excerpt("checks.py", "w[i, j] += eps                          # nudge up", 6),
}
for name, src in data["code"].items():
    widest = max(len(l) for l in src.split("\n"))
    print(f"\n--- code.{name}  ({len(src.splitlines())} lines, widest {widest}) ---\n{src}")

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False))
print(f"wrote {OUT.relative_to(ROOT)}")
for key in ("training", "next_char", "code_lines", "scale", "layernorm", "generation_demo"):
    print(f"\n[{key}]\n{json.dumps(data[key], ensure_ascii=False)[:900]}")
