"""
Episode 5 — Activation functions, loss functions, and learning.

Everything shown in the episode, computed from the formulas and then checked
against PyTorch's own implementations:

    1. why a network needs a nonlinearity: two linear layers collapse into one
    2. the five activation functions: linear, sigmoid, tanh, ReLU, GELU
    3. bends add up: a sum of ReLU "hinges" approximates a curve
    4. logits -> softmax -> probabilities          (the course's next-token example)
    5. mean squared error                          (TinyNet's prediction)
    6. cross-entropy loss, L = -ln p(correct token)
    7. the bridge to learning: change one weight, and the loss changes

Run:  python python_demos/ep05_activations_and_losses.py
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)   # avoid float32 round-off noise in printed values


def heading(title: str) -> None:
    print("\n" + "=" * 74 + f"\n{title}\n" + "=" * 74)


def fmt(t: torch.Tensor, digits: int = 3) -> str:
    """A tensor as a tidy list of rounded numbers (and never '-0.0')."""
    return "[" + ", ".join(f"{v + 0.0:.{digits}f}" for v in t.flatten().tolist()) + "]"


# ----------------------------------------------------------------------------
# The course's running examples (same numbers as python_demos/course_examples.py)
# ----------------------------------------------------------------------------
# TinyNet: 2 inputs -> 2 hidden neurons -> 1 output
x = torch.tensor([1.0, 2.0])                    # input
W1 = torch.tensor([[0.5, -0.3], [0.8, 0.2]])    # layer-1 weights, shape (2, 2)
b1 = torch.tensor([0.1, -0.2])                  # layer-1 biases
W2 = torch.tensor([[0.6, 0.9]])                 # layer-2 weights, shape (1, 2)
b2 = torch.tensor([0.1])                        # layer-2 bias
y = 2.0                                         # the correct answer (target)

# Next-token example: "The cat sat on the ___"
# (illustrative logits for a 5-token toy vocabulary - NOT taken from a real model)
CANDIDATES = [" mat", " floor", " sofa", " roof", " moon"]
LOGITS = torch.tensor([3.2, 2.1, 1.4, 0.3, -1.0])


# ----------------------------------------------------------------------------
# The activation functions, each written straight from its formula
# ----------------------------------------------------------------------------
def linear(z: torch.Tensor) -> torch.Tensor:
    """Identity: the output is the input, unchanged."""
    return z


def sigmoid(z: torch.Tensor) -> torch.Tensor:
    """sigma(z) = 1 / (1 + e^(-z))            output between 0 and 1"""
    return 1.0 / (1.0 + torch.exp(-z))


def tanh(z: torch.Tensor) -> torch.Tensor:
    """tanh(z) = (e^z - e^(-z)) / (e^z + e^(-z))   output between -1 and 1"""
    return (torch.exp(z) - torch.exp(-z)) / (torch.exp(z) + torch.exp(-z))


def relu(z: torch.Tensor) -> torch.Tensor:
    """ReLU(z) = max(0, z)                    negative inputs become 0"""
    return torch.clamp(z, min=0.0)


def normal_cdf(z: torch.Tensor) -> torch.Tensor:
    """Phi(z): the standard normal cumulative distribution - the area under the
    bell curve to the left of z. It rises smoothly from 0 to 1, and Phi(0) = 0.5."""
    return 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))


def gelu(z: torch.Tensor) -> torch.Tensor:
    """GELU(z) = z * Phi(z)                   a smooth version of ReLU"""
    return z * normal_cdf(z)


# ----------------------------------------------------------------------------
# Softmax and the two loss functions, by hand
# ----------------------------------------------------------------------------
def softmax(logits: torch.Tensor) -> torch.Tensor:
    exps = torch.exp(logits)         # step 1: e^logit  - every score becomes positive
    return exps / exps.sum()         # step 2: divide by the total - now they sum to 1


def mse(y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return ((y_hat - y) ** 2).mean()           # squared errors, averaged over the examples


def cross_entropy(logits: torch.Tensor, target: int) -> torch.Tensor:
    probs = softmax(logits)
    return -torch.log(probs[target])           # minus the log of p(correct token)


# ----------------------------------------------------------------------------
# A sum of ReLU hinges that follows a curve
# ----------------------------------------------------------------------------
def curve(t: torch.Tensor) -> torch.Tensor:
    """The smooth target curve drawn in the episode."""
    return torch.sin(t) + 0.3 * t


def hinge_fit(t: torch.Tensor, n_hinges: int, lo: float = 0.0, hi: float = 6.0,
              use: int | None = None) -> torch.Tensor:
    """Approximate `curve` on [lo, hi] with a sum of ReLU hinges:

        f(t) ~ c + v_0 * ReLU(t - k_0) + v_1 * ReLU(t - k_1) + ...

    Hinge i switches on at the knot k_i and CHANGES the slope by v_i from there on.
    This is exactly a network with one hidden layer of `n_hinges` ReLU neurons
    (hidden weights 1, hidden biases -k_i, output weights v_i, output bias c).
    `use` keeps only the first few hinges (to show them being added one by one)."""
    knots = torch.linspace(lo, hi, n_hinges + 1)                     # n_hinges straight pieces
    heights = curve(knots)
    slopes = (heights[1:] - heights[:-1]) / (knots[1:] - knots[:-1])  # slope of each piece
    bends = torch.cat([slopes[:1], slopes[1:] - slopes[:-1]])         # change of slope at each knot
    out = torch.full_like(t, heights[0].item())
    for i in range(n_hinges if use is None else use):
        out = out + bends[i] * relu(t - knots[i])
    return out


if __name__ == "__main__":
    # ------------------------------------------------------------------ 1
    heading("1. Without an activation function, two layers collapse into one")
    two_layers = W2 @ (W1 @ x + b1) + b2            # layer 1, then layer 2, NO activation
    W = W2 @ W1                                     # one combined weight matrix
    b = W2 @ b1 + b2                                # one combined bias
    one_layer = W @ x + b
    print(f"  W2 @ W1          = {fmt(W, 2)}     <- the weights of ONE equivalent layer")
    print(f"  W2 @ b1 + b2     = {fmt(b, 2)}          <- its bias")
    print(f"  input x = {fmt(x, 0)}")
    print(f"    two layers:  W1 x + b1 = {fmt(W1 @ x + b1, 1)},  then  W2 (...) + b2 = {two_layers.item():.3f}")
    print(f"    one layer:   (W2 W1) x + (W2 b1 + b2)          = {one_layer.item():.3f}")
    assert torch.allclose(two_layers, one_layer)
    x_other = torch.tensor([3.0, -1.0])
    print(f"  input x = {fmt(x_other, 0)}")
    print(f"    two layers = {(W2 @ (W1 @ x_other + b1) + b2).item():.3f}    one layer = {(W @ x_other + b).item():.3f}")
    torch.manual_seed(0)
    for _ in range(1000):                           # ... and for any input whatsoever
        r = torch.randn(2) * 10
        assert torch.allclose(W2 @ (W1 @ r + b1) + b2, W @ r + b)
    print("  ✓ identical for 1,000 random inputs: the second layer added nothing")
    with_sigmoid = W2 @ sigmoid(W1 @ x + b1) + b2
    print(f"  with a sigmoid between the layers (the real TinyNet): ŷ = {with_sigmoid.item():.3f}"
          f"   <- no single linear layer computes this for every x")

    # ------------------------------------------------------------------ 2
    heading("2. The activation functions, from their formulas, checked against PyTorch")
    z = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
    table = {
        "linear":  (linear(z), z),
        "sigmoid": (sigmoid(z), torch.sigmoid(z)),
        "tanh":    (tanh(z), torch.tanh(z)),
        "ReLU":    (relu(z), torch.relu(z)),
        "GELU":    (gelu(z), F.gelu(z)),
    }
    print(f"  {'z':>8} = {fmt(z, 0)}")
    for name, (mine, theirs) in table.items():
        assert torch.allclose(mine, theirs, atol=1e-12), name
        print(f"  {name:>8} = {fmt(mine)}")
    print("  ✓ all five match torch.sigmoid / torch.tanh / torch.relu / torch.nn.functional.gelu")
    print(f"\n  Φ(z), the 'probability-like weight' inside GELU = {fmt(normal_cdf(z))}")
    print(f"  GELU(1) = 1 × Φ(1) = 1 × {normal_cdf(torch.tensor(1.0)).item():.3f} = {gelu(torch.tensor(1.0)).item():.3f}")
    print(f"  GELU(-1) = -1 × Φ(-1) = -1 × {normal_cdf(torch.tensor(-1.0)).item():.3f} = {gelu(torch.tensor(-1.0)).item():.3f}")
    zmin = torch.linspace(-3, 0, 30001)
    i_min = torch.argmin(gelu(zmin))
    print(f"  lowest point of GELU: {gelu(zmin)[i_min].item():.3f} at z = {zmin[i_min].item():.2f}  (the small dip below zero)")
    print(f"  far from zero GELU behaves like ReLU:  GELU(3) = {gelu(torch.tensor(3.0)).item():.3f},  GELU(-3) = {gelu(torch.tensor(-3.0)).item():.3f}")
    # GPT-2's original code used a tanh-based approximation of GELU; it is very close to the exact one
    zz = torch.linspace(-6, 6, 1201)
    gap = (F.gelu(zz) - F.gelu(zz, approximate="tanh")).abs().max().item()
    print(f"  (largest gap between exact GELU and GPT-2's tanh approximation on [-6, 6]: {gap:.4f})")

    print("\n  saturation: the SLOPE of each curve, measured numerically")
    h = 1e-6
    pts = torch.tensor([0.0, 1.0, 2.0, 3.0, 6.0])
    print(f"  {'z':>8} = {fmt(pts, 0)}")
    for name, fn in (("sigmoid", sigmoid), ("tanh", tanh), ("ReLU", relu), ("GELU", gelu)):
        slope = (fn(pts + h) - fn(pts - h)) / (2 * h)
        print(f"  {name:>8} slope = {fmt(slope, 4)}")
    print("  sigmoid and tanh go flat at the ends (slope -> 0); ReLU and GELU keep a slope of about 1")
    print(f"  sigmoid at the far ends:  z = -6: e^(-z) = {math.exp(6):.1f}, sigma = {sigmoid(torch.tensor(-6.0)).item():.3f}"
          f"     z = 6: e^(-z) = {math.exp(-6):.3f}, sigma = {sigmoid(torch.tensor(6.0)).item():.3f}")

    # ------------------------------------------------------------------ 3
    heading("3. Bends add up: ReLU hinges approximating the curve  sin(t) + 0.3 t  on [0, 6]")
    t = torch.linspace(0.0, 6.0, 601)
    straight = curve(t[:1]) + (curve(t[-1:]) - curve(t[:1])) / 6.0 * t     # best a hinge-free network can do here: a line
    print(f"  one straight line through the end points: largest error = {(straight - curve(t)).abs().max().item():.3f}")
    for n in (2, 3, 6, 12, 24):
        err = (hinge_fit(t, n) - curve(t)).abs().max().item()
        print(f"  {n:2d} ReLU hinges: largest error = {err:.3f}")
    knots = torch.linspace(0.0, 6.0, 7)
    heights = curve(knots)
    slopes = (heights[1:] - heights[:-1])
    bends = torch.cat([slopes[:1], slopes[1:] - slopes[:-1]])
    print(f"  the 6-hinge network shown on screen: hinges at t = {fmt(knots[:-1], 0)}")
    print(f"    slope change added by each hinge  = {fmt(bends, 2)}")
    print(f"    slope of each straight piece      = {fmt(slopes, 2)}")

    # ------------------------------------------------------------------ 4
    heading("4. Logits -> softmax -> probabilities      prompt: 'The cat sat on the'")
    exps = torch.exp(LOGITS)
    probs = softmax(LOGITS)
    print(f"  sum of e^logit = {exps.sum().item():.2f}")
    for tok, lg, e, p in zip(CANDIDATES, LOGITS.tolist(), exps.tolist(), probs.tolist()):
        print(f"    {tok!r:9s} logit {lg:5.1f}    e^logit {e:6.2f}    probability {e:6.2f} / {exps.sum().item():.2f} = {p:.3f}")
    print(f"  probabilities add up to {probs.sum().item():.3f}")
    assert torch.allclose(probs, torch.softmax(LOGITS, dim=0))
    print("  ✓ matches torch.softmax")
    print(f"  ' mat' is ahead of ' floor' by {LOGITS[0] - LOGITS[1]:.1f} logits  ->  e^1.1 = {math.exp(1.1):.2f} times the probability"
          f"  ({probs[0].item():.3f} / {probs[1].item():.3f} = {(probs[0] / probs[1]).item():.2f})")
    print(f"  a real model has one logit per vocabulary token: GPT-2 has 50,257 of them")

    # ------------------------------------------------------------------ 5
    heading("5. Mean squared error")
    y_hat = W2 @ sigmoid(W1 @ x + b1) + b2            # TinyNet's forward pass (Episode 4)
    err = y_hat.item() - y
    print(f"  TinyNet: prediction ŷ = {y_hat.item():.3f}, target y = {y}")
    print(f"    error          ŷ - y        = {err:.3f}")
    print(f"    squared error  (ŷ - y)²     = {err ** 2:.3f}")
    print(f"    course loss    ½ (ŷ - y)²   = {0.5 * err ** 2:.3f}")
    assert abs(F.mse_loss(y_hat, torch.tensor([y])).item() - err ** 2) < 1e-12
    print(f"  ✓ torch.nn.functional.mse_loss = {F.mse_loss(y_hat, torch.tensor([y])).item():.3f}  (PyTorch has no ½; the ½ is our convenience)")
    # averaging over several examples (the second and third examples are made up for illustration)
    preds = torch.tensor([y_hat.item(), 2.5, 4.0])
    targets = torch.tensor([2.0, 3.0, 3.5])
    sq = (preds - targets) ** 2
    print(f"  three examples: predictions {fmt(preds)}, targets {fmt(targets, 1)}")
    print(f"    squared errors {fmt(sq)}  ->  mean = {mse(preds, targets).item():.3f}")
    assert torch.allclose(mse(preds, targets), F.mse_loss(preds, targets))
    print("  ✓ matches torch.nn.functional.mse_loss")

    # ------------------------------------------------------------------ 6
    heading("6. Cross-entropy loss:  L = -ln p(correct token)")
    for tok in (" mat", " moon"):
        i = CANDIDATES.index(tok)
        mine = cross_entropy(LOGITS, i)
        theirs = F.cross_entropy(LOGITS[None, :], torch.tensor([i]))   # PyTorch wants the logits
        assert torch.allclose(mine, theirs)
        print(f"  if the correct token is {tok!r:7s}: p = {probs[i].item():.4f}   L = -ln({probs[i].item():.4f}) = {mine.item():.3f}")
    print("  ✓ matches torch.nn.functional.cross_entropy")
    one_hot = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0])                  # the target as a vector: 1 for ' mat', 0 elsewhere
    general = -(one_hot * torch.log(probs)).sum()
    print(f"  general formula -Σ y_i ln p_i with the one-hot target {fmt(one_hot, 0)} = {general.item():.3f}  (same number)")
    print("  the -ln curve:")
    for p in (1.0, 0.9, 0.5, 0.1, 0.01, 0.001):
        print(f"    p(correct) = {p:<6}  ->  L = {-math.log(p) + 0.0:.3f}")
    print(f"  a model that spreads its probability evenly over GPT-2's 50,257 tokens: L = ln(50257) = {math.log(50257):.2f}")
    # Probabilities share a total of 1: raise the logit of ' mat' and every other probability falls.
    raised = LOGITS.clone()
    raised[0] = 5.0
    print(f"  if the logit of ' mat' rose from 3.2 to 5.0: probabilities {fmt(softmax(raised))}, loss {cross_entropy(raised, 0).item():.3f}")
    # An LLM's training loss is the AVERAGE of this number over every position in the text.
    # (Illustrative per-position losses for "The cat sat on the mat" - only the last one, 0.450, is computed above.)
    per_token = torch.tensor([3.1, 2.4, 1.2, 0.9, cross_entropy(LOGITS, 0).item()])
    print(f"  averaging over positions, e.g. losses {fmt(per_token, 2)}  ->  mean {per_token.mean().item():.2f}")

    # ------------------------------------------------------------------ 7
    heading("7. The bridge to learning: change one weight, and the loss changes")
    loss_before = 0.5 * (y_hat.item() - y) ** 2
    W2_nudged = torch.tensor([[0.6, 1.0]])            # the weight 0.9 turned up to 1.0
    y_hat_after = W2_nudged @ sigmoid(W1 @ x + b1) + b2
    loss_after = 0.5 * (y_hat_after.item() - y) ** 2
    print(f"  weight 0.9:  ŷ = {y_hat.item():.3f}   L = {loss_before:.3f}")
    print(f"  weight 1.0:  ŷ = {y_hat_after.item():.3f}   L = {loss_after:.3f}")
    print("  The loss went down. Which weights to change, and by how much, is backpropagation (Episode 6).")

    # ------------------------------------------------------------------ check for exercise 1
    heading("Exercise 1 (answer): logits [2, 1, 0]")
    ex = torch.tensor([2.0, 1.0, 0.0])
    print(f"  softmax = {fmt(softmax(ex))}   sum = {softmax(ex).sum().item():.3f}")
    print(f"  loss if the first token is correct = {cross_entropy(ex, 0).item():.3f}")
    print(f"  loss if the last token is correct  = {cross_entropy(ex, 2).item():.3f}")
