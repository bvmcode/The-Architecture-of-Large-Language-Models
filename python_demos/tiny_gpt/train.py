"""
tiny_gpt/train.py — train the tiny GPT on a megabyte of Shakespeare.

Episode 15 of "The Architecture of Large Language Models".

The training loop is the one from Episodes 7 and 12:

    batch -> forward pass -> cross-entropy loss -> loss.backward() -> AdamW step

Run (a few minutes on a laptop; uses Apple MPS or CUDA when present, else CPU):

    .venv/bin/python python_demos/tiny_gpt/train.py
    .venv/bin/python python_demos/tiny_gpt/train.py --steps 300 --out /tmp/quick   # short test

Writes into results/ :  train_log.txt, samples.txt, summary.json, checkpoint.pt
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from model import CharTokenizer, GPTConfig, TinyGPT, count_parameters

HERE = Path(__file__).resolve().parent

# --- hyperparameters (Episode 3: chosen by people, not learned) -------------
CONTEXT = 128         # T: characters the model sees at once
D_MODEL = 128
N_HEADS = 4
N_LAYERS = 4
BATCH_SIZE = 64       # B: sequences per training step
MAX_STEPS = 5000      # number of parameter updates
LR_MAX = 1e-3         # peak learning rate (eta, Episode 6)
LR_MIN = 1e-4
WARMUP_STEPS = 100
WEIGHT_DECAY = 0.1
EVAL_EVERY = 100      # measure train / validation loss this often
EVAL_BATCHES = 40     # ... averaged over this many batches
SEED = 1337


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_data(path=HERE / "data" / "input.txt"):
    """Read the text, build the tokenizer, split 90% train / 10% validation."""
    text = Path(path).read_text(encoding="utf-8")
    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    return text, tokenizer, data[:n], data[n:]


def get_batch(data, batch_size, context, device):
    """Random chunks of text; targets = inputs shifted by one."""
    starts = torch.randint(len(data) - context - 1, (batch_size,))
    x = torch.stack([data[s : s + context] for s in starts])
    y = torch.stack([data[s + 1 : s + context + 1] for s in starts])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, data, batch_size, context, device, batches=EVAL_BATCHES):
    """Average loss over several random batches (no gradients needed)."""
    model.eval()
    losses = []
    for _ in range(batches):
        xb, yb = get_batch(data, batch_size, context, device)
        _, loss = model(xb, yb)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def lr_at(step, max_steps):
    """Learning-rate schedule (Episode 12): linear warm-up, then cosine decay."""
    if step < WARMUP_STEPS:
        return LR_MAX * (step + 1) / WARMUP_STEPS
    progress = (step - WARMUP_STEPS) / max(1, max_steps - WARMUP_STEPS)
    return LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def sample_text(model, tokenizer, device, prompt="\n", n=400, temperature=0.8, seed=SEED):
    """Generate n characters after the prompt, with a fixed seed."""
    torch.manual_seed(seed)
    model.eval()
    idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    out = model.generate(idx, n, temperature=temperature)
    model.train()
    return tokenizer.decode(out[0].tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=MAX_STEPS)
    ap.add_argument("--device", default=pick_device())
    ap.add_argument("--out", default=str(HERE / "results"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device, max_steps = args.device, args.steps
    torch.manual_seed(SEED)

    # 1. data and tokenizer
    text, tokenizer, train_data, val_data = load_data()
    print(f"text: {len(text):,} characters   vocabulary: {tokenizer.vocab_size} tokens"
          f"   train: {len(train_data):,}   validation: {len(val_data):,}")

    # 2. the model, with random weights
    cfg = GPTConfig(vocab_size=tokenizer.vocab_size, context=CONTEXT,
                    d_model=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS)
    model = TinyGPT(cfg).to(device)
    params = count_parameters(model)
    print(f"model: {params['total']:,} parameters   device: {device}")

    # 3. the optimizer (Episode 7)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR_MAX, weight_decay=WEIGHT_DECAY)

    sample_steps = sorted({0, 100, 300, 1000, max_steps // 2, max_steps} & set(range(max_steps + 1)))
    samples, log = [], []
    uniform = math.log(tokenizer.vocab_size)          # loss of a uniform guess
    print(f"a uniform guess would score ln({tokenizer.vocab_size}) = {uniform:.4f}\n")
    print(f"{'step':>6} {'train loss':>11} {'val loss':>10} {'lr':>9} {'seconds':>8}")

    train_seconds = 0.0
    for step in range(max_steps + 1):
        # every so often: measure both losses and write a sample
        if step % EVAL_EVERY == 0 or step == max_steps:
            train_loss = estimate_loss(model, train_data, BATCH_SIZE, CONTEXT, device)
            val_loss = estimate_loss(model, val_data, BATCH_SIZE, CONTEXT, device)
            log.append((step, train_loss, val_loss))
            print(f"{step:>6} {train_loss:>11.4f} {val_loss:>10.4f} {lr_at(step, max_steps):>9.6f} {train_seconds:>8.1f}")
        if step in sample_steps:
            samples.append((step, sample_text(model, tokenizer, device)))
        if step == max_steps:
            break

        t0 = time.time()
        for group in optimizer.param_groups:           # set this step's learning rate
            group["lr"] = lr_at(step, max_steps)

        # ---- one training step (Episode 12) ----
        xb, yb = get_batch(train_data, BATCH_SIZE, CONTEXT, device)
        logits, loss = model(xb, yb)      # forward pass, and the loss
        optimizer.zero_grad()             # forget the previous gradients
        loss.backward()                   # backpropagation (Episode 6)
        optimizer.step()                  # AdamW update of every weight
        # -----------------------------------------
        if device == "mps":
            torch.mps.synchronize()
        train_seconds += time.time() - t0

    # 4. save everything the episode shows
    with open(out / "train_log.txt", "w") as f:
        f.write(f"# tiny GPT on tiny Shakespeare — {params['total']:,} parameters, device {device}\n")
        f.write(f"# loss of a uniform guess: ln({tokenizer.vocab_size}) = {uniform:.4f}\n")
        f.write("step\ttrain_loss\tval_loss\n")
        for step, tr, va in log:
            f.write(f"{step}\t{tr:.4f}\t{va:.4f}\n")
    with open(out / "samples.txt", "w") as f:
        f.write("Samples generated during training (temperature 0.8, same random seed each time).\n")
        for step, s in samples:
            f.write(f"\n{'=' * 24} step {step} {'=' * 24}\n{s}\n")
    torch.save({"model": model.state_dict(), "config": cfg.__dict__, "chars": tokenizer.chars,
                "step": max_steps}, out / "checkpoint.pt")
    best = min(log, key=lambda r: r[2])
    summary = {
        "device": device,
        "torch_version": torch.__version__,
        "data": {"characters": len(text), "train_tokens": len(train_data), "val_tokens": len(val_data)},
        "vocab_size": tokenizer.vocab_size,
        "config": cfg.__dict__,
        "training": {"batch_size": BATCH_SIZE, "steps": max_steps, "lr_max": LR_MAX, "lr_min": LR_MIN,
                     "warmup_steps": WARMUP_STEPS, "weight_decay": WEIGHT_DECAY, "optimizer": "AdamW",
                     "characters_seen": BATCH_SIZE * CONTEXT * max_steps, "seed": SEED},
        "parameters": params,
        "ln_vocab": round(uniform, 4),
        "initial_train_loss": round(log[0][1], 4),
        "initial_val_loss": round(log[0][2], 4),
        "final_train_loss": round(log[-1][1], 4),
        "final_val_loss": round(log[-1][2], 4),
        "best_val_loss": round(best[2], 4),
        "best_val_step": best[0],
        "final_val_perplexity": round(math.exp(log[-1][2]), 3),
        "training_seconds": round(train_seconds, 1),
        "log": [{"step": s, "train": round(a, 4), "val": round(b, 4)} for s, a, b in log],
        "samples": [{"step": s, "text": t} for s, t in samples],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\ntraining time: {train_seconds:.1f} s   final train loss {log[-1][1]:.4f}   final val loss {log[-1][2]:.4f}")
    print(f"\n--- sample after {max_steps} steps ---\n{samples[-1][1]}")
    print(f"\nsaved: {out}/train_log.txt, samples.txt, summary.json, checkpoint.pt")


if __name__ == "__main__":
    main()
