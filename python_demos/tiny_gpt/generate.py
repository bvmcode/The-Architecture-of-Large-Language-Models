"""
tiny_gpt/generate.py — write text with the trained tiny GPT.

Episode 15 of "The Architecture of Large Language Models".

Generation is the autoregressive loop from Episode 13: run the forward pass,
turn the logits at the last position into probabilities, sample one character,
append it, and repeat (see TinyGPT.generate in model.py).

    .venv/bin/python python_demos/tiny_gpt/generate.py --prompt "ROMEO:" --tokens 400
    .venv/bin/python python_demos/tiny_gpt/generate.py --temperature 0.5 --top_k 10
    .venv/bin/python python_demos/tiny_gpt/generate.py --compare     # writes results/generation_demo.txt

Train first (train.py) — this script loads results/checkpoint.pt.
"""
import argparse
from pathlib import Path

import torch

from model import CharTokenizer, GPTConfig, TinyGPT

HERE = Path(__file__).resolve().parent


def load_model(path=HERE / "results" / "checkpoint.pt", device="cpu"):
    """Rebuild the tokenizer and the model from a saved checkpoint."""
    ckpt = torch.load(path, map_location=device)
    tokenizer = CharTokenizer("".join(ckpt["chars"]))    # same vocabulary as in training
    model = TinyGPT(GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()                                          # inference: weights frozen
    return model, tokenizer


def generate_text(model, tokenizer, prompt, tokens, temperature=0.8, top_k=None, seed=0):
    torch.manual_seed(seed)
    device = next(model.parameters()).device
    idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)   # (1, T)
    out = model.generate(idx, tokens, temperature=temperature, top_k=top_k)
    return tokenizer.decode(out[0].tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="ROMEO:")
    ap.add_argument("--tokens", type=int, default=400)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--compare", action="store_true",
                    help="same prompt and seed at several sampling settings; saved to results/generation_demo.txt")
    args = ap.parse_args()

    model, tokenizer = load_model(device=args.device)

    if not args.compare:
        print(generate_text(model, tokenizer, args.prompt, args.tokens, args.temperature, args.top_k, args.seed))
        return

    settings = [(0.3, None), (0.8, None), (1.0, None), (1.5, None), (1.0, 5)]
    lines = [f"Prompt: {args.prompt!r}   seed: {args.seed}   (trained tiny GPT, results/checkpoint.pt)"]
    for temperature, top_k in settings:
        text = generate_text(model, tokenizer, args.prompt, 240, temperature, top_k, args.seed)
        lines.append(f"\n{'=' * 16} temperature {temperature}, top_k {top_k} {'=' * 16}\n{text}")
    report = "\n".join(lines)
    print(report)
    (HERE / "results" / "generation_demo.txt").write_text(report + "\n")


if __name__ == "__main__":
    main()
