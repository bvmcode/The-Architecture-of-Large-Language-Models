"""
Episode 4 — forward propagation: how a neural network turns an input into a prediction.

We push ONE input through TinyNet, the small network used throughout this module

    2 inputs  →  2 hidden neurons (sigmoid)  →  1 linear output neuron

and we do it three different ways. All three must give the same answer, 1.058:

    1. neuron by neuron, in plain Python      (exactly the arithmetic done on screen)
    2. as matrix operations on tensors        (z = W x + b,  a = f(z)), printing every shape
    3. with PyTorch's ready-made layer, torch.nn.Linear

Then two extensions from the episode:

    4. a batch: several inputs pushed through at once by stacking them into a matrix
    5. a generic forward(layers, x) that works for a network of any depth

Run:  python python_demos/ep04_forward_propagation.py
"""
from __future__ import annotations

import math

import torch
from torch import nn

torch.set_default_dtype(torch.float64)   # avoid float32 round-off noise in printed values
torch.set_printoptions(precision=4, sci_mode=False)


def shape(t: torch.Tensor) -> str:
    """A tensor's shape written the way the episode writes it: rows × columns."""
    return " × ".join(str(n) for n in t.shape)


def heading(title: str) -> None:
    print("\n" + "=" * 72 + f"\n{title}\n" + "=" * 72)


# ----------------------------------------------------------------------------
# 1. Neuron by neuron, in plain Python (no libraries at all)
# ----------------------------------------------------------------------------
def sigmoid(z: float) -> float:
    """The sigmoid activation function: squashes any number into the range 0..1."""
    return 1.0 / (1.0 + math.exp(-z))


def forward_neuron_by_neuron(x1: float, x2: float, verbose: bool = True) -> float:
    # hidden neuron 1: weights 0.5 and -0.3, bias 0.1
    z1 = 0.5 * x1 + (-0.3) * x2 + 0.1       # weighted sum
    a1 = sigmoid(z1)                        # activation

    # hidden neuron 2: weights 0.8 and 0.2, bias -0.2   (the neuron from Episode 3)
    z2 = 0.8 * x1 + 0.2 * x2 + (-0.2)
    a2 = sigmoid(z2)

    # output neuron: its inputs are the hidden ACTIVATIONS, not x1 and x2.
    # It is linear (no activation function), so its weighted sum is the prediction.
    y_hat = 0.6 * a1 + 0.9 * a2 + 0.1

    if verbose:
        print(f"  hidden neuron 1:  z = 0.5·{x1:g} + (−0.3)·{x2:g} + 0.1  = {z1:.3f}   a = σ(z) = {a1:.3f}")
        print(f"  hidden neuron 2:  z = 0.8·{x1:g} + 0.2·{x2:g} − 0.2     = {z2:.3f}   a = σ(z) = {a2:.3f}")
        print(f"  output neuron:    ŷ = 0.6·{a1:.3f} + 0.9·{a2:.3f} + 0.1 = {y_hat:.3f}")
    return y_hat


# ----------------------------------------------------------------------------
# 2. The same computation as matrix operations
#    Vectors are COLUMNS, and W has one ROW per neuron: shape (outputs × inputs).
# ----------------------------------------------------------------------------
x = torch.tensor([[1.0], [2.0]])               # 2 × 1
W1 = torch.tensor([[0.5, -0.3], [0.8, 0.2]])   # 2 × 2
b1 = torch.tensor([[0.1], [-0.2]])             # 2 × 1
W2 = torch.tensor([[0.6, 0.9]])                # 1 × 2
b2 = torch.tensor([[0.1]])                     # 1 × 1
y = 2.0                                        # the target (the correct answer)


def forward_matrices(x):
    z1 = W1 @ x + b1          # weighted sums of layer 1
    a1 = torch.sigmoid(z1)    # activations, entry by entry
    y_hat = W2 @ a1 + b2      # layer 2 is linear
    return y_hat


def print_shapes(x: torch.Tensor) -> None:
    """The same three lines again, printing the shape and values of every tensor."""
    z1 = W1 @ x + b1
    a1 = torch.sigmoid(z1)
    y_hat = W2 @ a1 + b2
    for name, t in [("x", x), ("W1", W1), ("b1", b1), ("z1 = W1 @ x + b1", z1), ("a1 = sigmoid(z1)", a1),
                    ("W2", W2), ("b2", b2), ("y_hat = W2 @ a1 + b2", y_hat)]:
        print(f"  {name:<22} shape {shape(t):<6}  values {[round(v, 3) for v in t.flatten().tolist()]}")
    print("  each row of W1 is one neuron:")
    for i, row in enumerate(W1):
        dot = (row * x.flatten()).sum().item()
        print(f"    row {i + 1} · x = {dot:+.1f}   + bias {b1[i].item():+.1f}  →  z = {dot + b1[i].item():.1f}")
    print(f"  layer 2:  W2 @ a1 = {(W2 @ a1).item():.3f}   + bias {b2.item():+.1f}  →  y_hat = {y_hat.item():.3f}")


# ----------------------------------------------------------------------------
# 3. With torch.nn.Linear — the layer every real model is built from
#    nn.Linear(n_inputs, n_outputs) stores a weight matrix of shape
#    (n_outputs × n_inputs) and a bias, and computes  W x + b  for us.
# ----------------------------------------------------------------------------
def build_tinynet():
    layer1 = nn.Linear(2, 2)   # 2 inputs → 2 neurons
    layer2 = nn.Linear(2, 1)   # 2 inputs → 1 neuron
    with torch.no_grad():      # set our own values
        layer1.weight.copy_(W1)
        layer1.bias.copy_(b1.flatten())
        layer2.weight.copy_(W2)
        layer2.bias.copy_(b2.flatten())
    return layer1, layer2


def forward_nn_linear(rows):
    layer1, layer2 = build_tinynet()
    a1 = torch.sigmoid(layer1(rows))
    y_hat = layer2(a1)
    return y_hat


x_row = x.T                    # x as one row: 1 × 2


def describe_nn_linear(rows: torch.Tensor) -> None:
    """`rows` holds one input per ROW, shape (batch × 2) — PyTorch's convention."""
    layer1, layer2 = build_tinynet()
    a1 = torch.sigmoid(layer1(rows))
    print(f"  layer1.weight shape {shape(layer1.weight)}   layer1.bias shape {shape(layer1.bias)}")
    print(f"  layer2.weight shape {shape(layer2.weight)}   layer2.bias shape {shape(layer2.bias)}")
    n_params = sum(p.numel() for layer in (layer1, layer2) for p in layer.parameters())
    print(f"  parameters in total: {n_params}")
    print(f"  input shape {shape(rows)} → hidden {shape(a1)} → output {shape(layer2(a1))}")


# ----------------------------------------------------------------------------
# 4. A batch: three inputs at once
#    Stack the inputs side by side as the COLUMNS of a matrix X (2 × 3).
#    W1 @ X then computes the weighted sums for all three in one operation;
#    the bias column is added to every column.
# ----------------------------------------------------------------------------
X = torch.tensor([[1.0, 0.0, 3.0],
                  [2.0, 1.0, 1.0]])              # three inputs: (1,2), (0,1), (3,1)


def forward_batch(X: torch.Tensor, verbose: bool = True) -> torch.Tensor:
    WX = W1 @ X                  # 2 × 3: one column per input
    Z1 = WX + b1                 # b1 (2 × 1) is added to every column
    A1 = torch.sigmoid(Z1)
    Y_hat = W2 @ A1 + b2         # 1 × 3: one prediction per input
    if verbose:
        print(f"  X      shape {shape(X)}  columns are the inputs")
        print(f"  W1 @ X shape {shape(WX)}  {[[round(v, 1) for v in r] for r in WX.tolist()]}")
        print(f"  Z1     shape {shape(Z1)}  {[[round(v, 1) for v in r] for r in Z1.tolist()]}")
        print(f"  A1     shape {shape(A1)}  {[[round(v, 3) for v in r] for r in A1.tolist()]}")
        print(f"  Y_hat  shape {shape(Y_hat)}  {[round(v, 3) for v in Y_hat.flatten().tolist()]}")
    return Y_hat


# ----------------------------------------------------------------------------
# 5. Any depth: a⁽⁰⁾ = x, then for every layer  z = W a + b,  a = f(z)
# ----------------------------------------------------------------------------
def forward(layers, x: torch.Tensor, verbose: bool = False) -> torch.Tensor:
    """layers is a list of (W, b, f): weight matrix, bias column, activation function."""
    a = x                                    # a⁽⁰⁾ = x
    if verbose:
        print(f"  a0 = x          shape {shape(a)}")
    for l, (W, b, f) in enumerate(layers, start=1):
        z = W @ a + b                        # z⁽ˡ⁾ = W⁽ˡ⁾ a⁽ˡ⁻¹⁾ + b⁽ˡ⁾
        a = f(z)                             # a⁽ˡ⁾ = f(z⁽ˡ⁾)
        if verbose:
            vals = [round(v, 2) for v in a.flatten().tolist()]
            print(f"  layer {l}: W{l} shape {shape(W)}  →  a{l} shape {shape(a)}  values {vals}")
    return a


def identity(z: torch.Tensor) -> torch.Tensor:
    """The 'activation' of a linear layer: it leaves z unchanged."""
    return z


def random_network(sizes: list[int], seed: int = 0):
    """An illustrative network with random weights, e.g. sizes = [3, 4, 4, 2]."""
    g = torch.Generator().manual_seed(seed)
    layers = []
    for l, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:]), start=1):
        W = torch.randn(n_out, n_in, generator=g)        # shape (outputs × inputs)
        b = torch.randn(n_out, 1, generator=g)
        f = identity if l == len(sizes) - 1 else torch.sigmoid   # linear output layer
        layers.append((W, b, f))
    return layers


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    heading("1. Neuron by neuron (plain Python)")
    y_hat_1 = forward_neuron_by_neuron(1.0, 2.0)

    heading("2. As matrix operations:  z = W x + b,  a = f(z)")
    print_shapes(x)
    y_hat_2 = forward_matrices(x)
    print(f"  y_hat = {y_hat_2.item():.3f}")

    heading("3. With torch.nn.Linear")
    describe_nn_linear(x_row)
    y_hat_3 = forward_nn_linear(x_row)
    print(f"  y_hat = {y_hat_3.item():.3f}")

    # all three agree with each other and with the value shown in the episode
    assert abs(y_hat_1 - 1.058) < 5e-4
    assert abs(y_hat_2.item() - y_hat_1) < 1e-12
    assert abs(y_hat_3.item() - y_hat_1) < 1e-12
    print(f"\n  ✓ all three methods give ŷ = {y_hat_1:.3f}  (full precision {y_hat_1:.10f})")
    print(f"  the target is y = {y:g}, so the prediction is off by {y - y_hat_1:.3f}")

    heading("4. A batch of three inputs, stacked as the columns of X")
    Y_hat = forward_batch(X)
    for k in range(X.shape[1]):               # the batch must match one-at-a-time results
        single = forward_neuron_by_neuron(X[0, k].item(), X[1, k].item(), verbose=False)
        assert abs(Y_hat[0, k].item() - single) < 1e-12
    # nn.Linear handles a batch too — it expects one input per ROW, so we pass X.T (3 × 2)
    assert torch.allclose(forward_nn_linear(X.T).T, Y_hat)
    print("  ✓ the batch gives the same predictions as three separate forward passes")

    heading("5. A generic forward pass for any depth")
    tinynet = [(W1, b1, torch.sigmoid), (W2, b2, identity)]
    y_hat_5 = forward(tinynet, x)
    assert abs(y_hat_5.item() - y_hat_1) < 1e-12
    print(f"  TinyNet through forward(layers, x): ŷ = {y_hat_5.item():.3f}")
    print("  an illustrative 3-4-4-2 network (random weights):")
    deep = random_network([3, 4, 4, 2], seed=123)
    out = forward(deep, torch.tensor([[1.0], [2.0], [3.0]]), verbose=True)
    assert out.shape == (2, 1)
    n_params = sum(W.numel() + b.numel() for W, b, _ in deep)
    print(f"  parameters: (4·3 + 4) + (4·4 + 4) + (2·4 + 2) = {n_params}")
    assert n_params == 46

    heading("Exercise check: the input (2, 1)")
    forward_neuron_by_neuron(2.0, 1.0)

    heading("Scale check: the feed-forward layer of GPT-2 small")
    d_model, d_ff = 768, 3072
    print(f"  first weight matrix: {d_ff} × {d_model} = {d_ff * d_model:,} weights")
