"""
course_examples.py — the canonical numerical examples used across the whole course.

Several episodes return to the SAME small examples so that each new idea is
attached to numbers the viewer has already seen. This file is the single source
of truth for those numbers: every figure shown on screen can be reproduced by
running

    python python_demos/course_examples.py

Examples defined here
  1. TinyNet            the 2-2-1 network used for forward propagation (Ep 4),
                        backpropagation (Ep 6) and gradient descent (Ep 7)
  2. Next-token example "The cat sat on the ___" logits → softmax → cross-entropy
                        (Ep 1, 5, 11, 12, 13)
  3. Tiny attention     3 tokens, d_k = 2 scaled dot-product attention (Ep 9, 10)
  4. Real tokenization  GPT-2 BPE token ids for the course sentence (Ep 1, 8)
"""
from __future__ import annotations

import math

import torch

torch.set_default_dtype(torch.float64)   # avoid float32 round-off noise in printed values
torch.set_printoptions(precision=4, sci_mode=False)


# ----------------------------------------------------------------------------
# 1. TinyNet: 2 inputs → 2 hidden neurons (sigmoid) → 1 linear output
# ----------------------------------------------------------------------------
TINYNET = {
    "x": [1.0, 2.0],                      # input vector
    "W1": [[0.5, -0.3], [0.8, 0.2]],      # hidden-layer weights, shape (2, 2)
    "b1": [0.1, -0.2],                    # hidden-layer biases,  shape (2,)
    "W2": [[0.6, 0.9]],                   # output-layer weights, shape (1, 2)
    "b2": [0.1],                          # output-layer bias,    shape (1,)
    "y": 2.0,                             # target value
    "lr": 0.1,                            # learning rate used in Ep 6 / 7
}


def sigmoid(z: torch.Tensor) -> torch.Tensor:
    return 1.0 / (1.0 + torch.exp(-z))


def tinynet_forward(p: dict = TINYNET) -> dict:
    """Forward pass, keeping every intermediate value."""
    x = torch.tensor(p["x"])
    W1, b1 = torch.tensor(p["W1"]), torch.tensor(p["b1"])
    W2, b2 = torch.tensor(p["W2"]), torch.tensor(p["b2"])
    z1 = W1 @ x + b1            # weighted sums of the hidden layer
    a1 = sigmoid(z1)            # hidden activations
    z2 = W2 @ a1 + b2           # weighted sum of the output neuron
    y_hat = z2                  # linear output: prediction = z2
    loss = 0.5 * (y_hat - p["y"]) ** 2
    return {"x": x, "z1": z1, "a1": a1, "z2": z2, "y_hat": y_hat, "loss": loss}


def tinynet_backward_manual(p: dict = TINYNET) -> dict:
    """Backpropagation by hand: the chain rule, one step at a time."""
    f = tinynet_forward(p)
    x, a1, y_hat = f["x"], f["a1"], f["y_hat"]
    W2 = torch.tensor(p["W2"])
    dL_dyhat = y_hat - p["y"]                      # L = ½(ŷ − y)²  →  dL/dŷ = ŷ − y
    dL_dz2 = dL_dyhat                              # ŷ = z2          →  dŷ/dz2 = 1
    dL_dW2 = dL_dz2[:, None] * a1[None, :]         # z2 = W2·a1 + b2 →  dz2/dW2 = a1
    dL_db2 = dL_dz2                                #                    dz2/db2 = 1
    dL_da1 = W2.T @ dL_dz2                         #                    dz2/da1 = W2
    dL_dz1 = dL_da1 * a1 * (1 - a1)                # a1 = σ(z1)      →  σ'(z1) = a1(1 − a1)
    dL_dW1 = dL_dz1[:, None] * x[None, :]          # z1 = W1·x + b1  →  dz1/dW1 = x
    dL_db1 = dL_dz1
    return {"dL_dyhat": dL_dyhat, "dL_dz2": dL_dz2, "dL_dW2": dL_dW2, "dL_db2": dL_db2,
            "dL_da1": dL_da1, "dL_dz1": dL_dz1, "dL_dW1": dL_dW1, "dL_db1": dL_db1}


def tinynet_backward_autograd(p: dict = TINYNET) -> dict:
    """The same gradients from PyTorch's automatic differentiation."""
    x = torch.tensor(p["x"])
    W1 = torch.tensor(p["W1"], requires_grad=True)
    b1 = torch.tensor(p["b1"], requires_grad=True)
    W2 = torch.tensor(p["W2"], requires_grad=True)
    b2 = torch.tensor(p["b2"], requires_grad=True)
    y_hat = W2 @ torch.sigmoid(W1 @ x + b1) + b2
    loss = (0.5 * (y_hat - p["y"]) ** 2).sum()
    loss.backward()
    return {"dL_dW1": W1.grad, "dL_db1": b1.grad, "dL_dW2": W2.grad, "dL_db2": b2.grad}


def tinynet_step(p: dict = TINYNET) -> dict:
    """One gradient-descent update: parameter ← parameter − lr · gradient."""
    g = tinynet_backward_manual(p)
    q = dict(p)
    q["W1"] = (torch.tensor(p["W1"]) - p["lr"] * g["dL_dW1"]).tolist()
    q["b1"] = (torch.tensor(p["b1"]) - p["lr"] * g["dL_db1"]).tolist()
    q["W2"] = (torch.tensor(p["W2"]) - p["lr"] * g["dL_dW2"]).tolist()
    q["b2"] = (torch.tensor(p["b2"]) - p["lr"] * g["dL_db2"]).tolist()
    return q


# ----------------------------------------------------------------------------
# 2. Next-token prediction: "The cat sat on the ___"
#    (illustrative logits for a 5-word toy vocabulary — NOT taken from a real model)
# ----------------------------------------------------------------------------
NEXT_TOKEN = {
    "prompt": "The cat sat on the",
    "candidates": [" mat", " floor", " sofa", " roof", " moon"],
    "logits": [3.2, 2.1, 1.4, 0.3, -1.0],
    "target": " mat",
}


def softmax(logits: list[float], temperature: float = 1.0) -> list[float]:
    m = max(logits)
    exps = [math.exp((v - m) / temperature) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


def cross_entropy(probs: list[float], target_index: int) -> float:
    return -math.log(probs[target_index])


# ----------------------------------------------------------------------------
# 3. Tiny attention: 3 tokens, d_k = 2
# ----------------------------------------------------------------------------
ATTENTION = {
    "tokens": ["the", "cat", "sat"],
    # one row per token
    "Q": [[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]],
    "K": [[1.0, 1.0], [0.0, 2.0], [2.0, 0.0]],
    "V": [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
}


def attention(p: dict = ATTENTION, causal: bool = False) -> dict:
    Q, K, V = (torch.tensor(p[k]) for k in ("Q", "K", "V"))
    d_k = Q.shape[-1]
    scores = Q @ K.T                         # every query dotted with every key
    scaled = scores / math.sqrt(d_k)         # divide by √d_k
    if causal:                               # hide future tokens
        mask = torch.triu(torch.ones_like(scaled), diagonal=1).bool()
        scaled = scaled.masked_fill(mask, float("-inf"))
    weights = torch.softmax(scaled, dim=-1)  # each row sums to 1
    out = weights @ V                        # weighted sum of value vectors
    return {"scores": scores, "scaled": scaled, "weights": weights, "out": out}


# ----------------------------------------------------------------------------
# 4. Real tokenization with GPT-2's byte-pair encoding
# ----------------------------------------------------------------------------
def gpt2_tokens(text: str) -> list[tuple[int, str]]:
    import tiktoken  # downloads the GPT-2 vocabulary on first use
    enc = tiktoken.get_encoding("gpt2")
    return [(i, enc.decode([i])) for i in enc.encode(text)]


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 72, "\n1. TinyNet (2-2-1, sigmoid hidden layer, linear output, L = ½(ŷ − y)²)\n", "=" * 72, sep="")
    f = tinynet_forward()
    for k, v in f.items():
        print(f"  {k:6s} = {v.tolist()}")
    man, auto = tinynet_backward_manual(), tinynet_backward_autograd()
    print("\n  gradients by hand (chain rule):")
    for k, v in man.items():
        print(f"    {k:9s} = {[round(t, 4) for t in v.flatten().tolist()]}")
    print("\n  gradients from PyTorch autograd:")
    for k, v in auto.items():
        print(f"    {k:9s} = {[round(t, 4) for t in v.flatten().tolist()]}")
        assert torch.allclose(v, man[k], atol=1e-6), k
    print("  ✓ manual gradients match autograd")
    q = tinynet_step()
    print(f"\n  after one update (lr = {TINYNET['lr']}):")
    for k in ("W1", "b1", "W2", "b2"):
        print(f"    {k} = {[round(t, 4) for t in torch.tensor(q[k]).flatten().tolist()]}")
    f2 = tinynet_forward(q)
    print(f"    prediction {f['y_hat'].item():.4f} → {f2['y_hat'].item():.4f}   (target {TINYNET['y']})")
    print(f"    loss       {f['loss'].item():.4f} → {f2['loss'].item():.4f}")
    p = dict(TINYNET)
    print("\n  repeating the update:")
    for step in range(0, 21):
        if step in (0, 1, 2, 3, 5, 10, 20):
            ff = tinynet_forward(p)
            print(f"    step {step:2d}: prediction = {ff['y_hat'].item():.4f}   loss = {ff['loss'].item():.5f}")
        p = tinynet_step(p)

    print("\n" + "=" * 72, "\n2. Next-token prediction\n", "=" * 72, sep="")
    probs = softmax(NEXT_TOKEN["logits"])
    print(f"  prompt: {NEXT_TOKEN['prompt']!r}")
    exps = [math.exp(v) for v in NEXT_TOKEN["logits"]]
    print(f"  sum of e^logit = {sum(exps):.4f}")
    for tok, lg, e, pr in zip(NEXT_TOKEN["candidates"], NEXT_TOKEN["logits"], exps, probs):
        print(f"    {tok!r:9s} logit {lg:5.1f}   e^logit {e:8.4f}   probability {pr:.4f}")
    ti = NEXT_TOKEN["candidates"].index(NEXT_TOKEN["target"])
    print(f"  cross-entropy loss for target {NEXT_TOKEN['target']!r}: -ln({probs[ti]:.4f}) = {cross_entropy(probs, ti):.4f}")
    print(f"  loss if the target had been ' moon': -ln({probs[4]:.4f}) = {cross_entropy(probs, 4):.4f}")
    for T in (0.5, 1.0, 2.0):
        print(f"  temperature {T}: {[round(x, 3) for x in softmax(NEXT_TOKEN['logits'], T)]}")
    # cross-check against PyTorch
    lt = torch.tensor(NEXT_TOKEN["logits"])
    assert torch.allclose(torch.softmax(lt, 0), torch.tensor(probs), atol=1e-6)
    ce = torch.nn.functional.cross_entropy(lt[None, :], torch.tensor([ti])).item()
    assert abs(ce - cross_entropy(probs, ti)) < 1e-5
    print("  ✓ matches torch.softmax and torch.nn.functional.cross_entropy")

    print("\n" + "=" * 72, "\n3. Tiny scaled dot-product attention (3 tokens, d_k = 2)\n", "=" * 72, sep="")
    for causal in (False, True):
        r = attention(causal=causal)
        print(f"  causal mask = {causal}")
        for k, v in r.items():
            print(f"    {k:8s} = {[[round(t, 3) for t in row] for row in v.tolist()]}")
    Q, K, V = (torch.tensor(ATTENTION[k]) for k in ("Q", "K", "V"))
    ref = torch.nn.functional.scaled_dot_product_attention(Q[None], K[None], V[None])[0]
    assert torch.allclose(ref, attention()["out"], atol=1e-6)
    ref_c = torch.nn.functional.scaled_dot_product_attention(Q[None], K[None], V[None], is_causal=True)[0]
    assert torch.allclose(ref_c, attention(causal=True)["out"], atol=1e-6)
    print("  ✓ matches torch.nn.functional.scaled_dot_product_attention")

    print("\n" + "=" * 72, "\n4. GPT-2 byte-pair-encoding tokens\n", "=" * 72, sep="")
    try:
        for text in ("The cat sat on the mat", "The cat sat on the", "Tokenization is unbelievably useful!",
                     "unhappiness", " strawberry", "Hello, world! 12345"):
            toks = gpt2_tokens(text)
            print(f"  {text!r}\n    ids:    {[i for i, _ in toks]}\n    pieces: {[s for _, s in toks]}")
    except Exception as e:  # offline, or tiktoken not installed
        print(f"  (skipped: {e})")
