"""
Episode 7 — Gradient descent and training neural networks.

Every curve, trajectory and number shown in the episode is produced here:

    1. TinyNet trained for 20 steps        (the Episode 6 update, repeated)
    2. the learning rate                   too small / about right / too large, on L(w) = w²
       2b. a loss landscape with two valleys: where you start decides where you end
    3. batch vs. mini-batch vs. stochastic gradient descent; epochs and iterations
    4. underfitting and overfitting        train vs. validation loss; weight decay; dropout
    5. weight initialisation, and vanishing / exploding gradients
    6. SGD vs. momentum vs. Adam vs. AdamW (torch.optim) in a narrow valley

Run:  python python_demos/ep07_training_loop.py
      python python_demos/ep07_training_loop.py --export arrays.json   (also saves the arrays the animation uses)
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
import torch
import torch.nn as nn

torch.set_default_dtype(torch.float64)   # avoid float32 round-off noise in printed values

EXPORT: dict = {}                        # arrays used by the animation (written with --export)


def heading(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def r(values, digits: int = 4) -> list:
    """Round a (nested) list of numbers for export."""
    if isinstance(values, (list, tuple, np.ndarray)):
        return [r(v, digits) for v in values]
    return round(float(values), digits)


# =============================================================================
# 1. TinyNet, trained for 20 steps
# =============================================================================
def tinynet_parameters():
    """The course's TinyNet (same numbers as python_demos/course_examples.py)."""
    W1 = torch.tensor([[0.5, -0.3], [0.8, 0.2]], requires_grad=True)   # hidden-layer weights
    b1 = torch.tensor([0.1, -0.2], requires_grad=True)                 # hidden-layer biases
    W2 = torch.tensor([[0.6, 0.9]], requires_grad=True)                # output-layer weights
    b2 = torch.tensor([0.1], requires_grad=True)                       # output-layer bias
    return W1, b1, W2, b2


def train_tinynet(steps: int = 20, lr: float = 0.1, params=None):
    """Gradient descent: forward pass -> loss -> backward pass -> update, repeated."""
    x = torch.tensor([1.0, 2.0])      # the input
    y = 2.0                           # the correct answer (target)
    W1, b1, W2, b2 = params if params is not None else tinynet_parameters()
    history = []
    for step in range(steps + 1):
        y_hat = W2 @ torch.sigmoid(W1 @ x + b1) + b2     # forward pass
        loss = (0.5 * (y_hat - y) ** 2).sum()            # loss
        history.append((step, y_hat.item(), loss.item()))
        loss.backward()                                  # backward pass
        with torch.no_grad():
            for p in (W1, b1, W2, b2):
                p -= lr * p.grad                         # update
                p.grad.zero_()
    return history, (W1, b1, W2, b2)


def part1_tinynet() -> None:
    heading("1. Gradient descent on TinyNet: the Episode 6 update, repeated 20 times (η = 0.1)")
    history, params = train_tinynet(steps=20, lr=0.1)
    print("   step   prediction ŷ      loss L")
    for step, y_hat, loss in history:
        print(f"   {step:4d}   {y_hat:12.4f}   {loss:10.5f}")
    W1, b1, W2, b2 = params
    print(f"\n   target y = 2;  after 20 steps  ŷ = {history[20][1]:.3f},  L = {history[20][2]:.5f}")
    # the canonical numbers quoted throughout the course
    assert abs(history[0][2] - 0.444) < 5e-4 and abs(history[1][2] - 0.275) < 5e-4
    assert abs(history[2][2] - 0.167) < 5e-4 and abs(history[3][2] - 0.100) < 5e-4
    assert abs(history[5][2] - 0.035) < 5e-4 and abs(history[10][2] - 0.002) < 5e-4
    assert abs(history[20][2] - 0.00001) < 5e-6 and abs(history[20][1] - 1.996) < 5e-4
    print("   ✓ matches the course's canonical TinyNet trajectory")

    print("\n   The same network with other learning rates (loss after 1, 5, 20 steps):")
    for lr in (0.001, 0.01, 0.1, 1.0, 3.0):
        h, _ = train_tinynet(steps=20, lr=lr)
        print(f"     η = {lr:<6}  L: {h[0][2]:.3f} → {h[1][2]:.4f} → {h[5][2]:.4f} → {h[20][2]:.5f}")
    EXPORT["tinynet"] = {"yhat": r([h[1] for h in history]), "loss": r([h[2] for h in history], 5)}


# =============================================================================
# 2. The learning rate
# =============================================================================
def descend_1d(lr: float, w0: float = -2.0, steps: int = 20) -> list[float]:
    """Gradient descent on L(w) = w², whose slope is dL/dw = 2w."""
    w, path = w0, [w0]
    for _ in range(steps):
        grad = 2 * w              # the slope at the current position
        w = w - lr * grad         # step against the slope
        path.append(w)
    return path


def part2_learning_rate() -> None:
    heading("2. The learning rate η, on the simplest landscape: L(w) = w²  (start at w = −2)")
    rates = {"too small": 0.02, "about right": 0.3, "too large": 1.05}
    out = {}
    for name, lr in rates.items():
        path = descend_1d(lr)
        out[name] = path
        print(f"\n   η = {lr}  ({name});  each step multiplies w by (1 − 2η) = {1 - 2 * lr:+.2f}")
        print("     w:", "  ".join(f"{w:+.3f}" for w in path[:9]), "…")
        print("     L:", "  ".join(f"{w * w:6.3f}" for w in path[:9]), "…")
        print(f"     after 20 steps: w = {path[20]:+.4f},  L = {path[20] ** 2:.4f}")
    EXPORT["lr"] = {"rates": list(rates.values()), "paths": [r(out[k], 5) for k in rates]}


# --- 2b. a two-valley landscape ------------------------------------------------
def landscape(w1, w2):
    """An illustrative loss surface over two parameters, with two valleys and a saddle between them."""
    return 0.5 * (w1 ** 2 - 1) ** 2 + 0.15 * w1 + 0.5 * w2 ** 2 + 0.25


def landscape_grad(w1, w2):
    """Its gradient: the two partial derivatives (∂L/∂w1, ∂L/∂w2)."""
    return 2 * w1 * (w1 ** 2 - 1) + 0.15, w2


def descend_2d(start, lr: float = 0.1, steps: int = 60):
    w1, w2 = start
    path = [(w1, w2, landscape(w1, w2))]
    for _ in range(steps):
        g1, g2 = landscape_grad(w1, w2)
        w1, w2 = w1 - lr * g1, w2 - lr * g2          # step opposite the gradient
        path.append((w1, w2, landscape(w1, w2)))
    return path


def part2b_landscape() -> None:
    heading("2b. A loss landscape over two parameters: L(w₁, w₂) = ½(w₁² − 1)² + 0.15·w₁ + ½·w₂² + 0.25")
    # stationary points on the valley floor w2 = 0: roots of 2w³ − 2w + 0.15 = 0
    roots = sorted(np.roots([2, 0, -2, 0.15]).real)
    for name, w in zip(("global minimum", "saddle point  ", "local minimum "), roots):
        print(f"   {name}  at (w₁, w₂) = ({w:+.3f}, 0)   L = {landscape(w, 0):.3f}")
    starts = {"A": (-0.35, 1.25), "B": (0.55, 1.25), "S": (0.0835, 1.25)}
    out = {}
    for name, start in starts.items():
        path = descend_2d(start)
        out[name] = path
        g1, g2 = landscape_grad(*start)
        print(f"\n   start {name} = {start}:  gradient there = ({g1:+.3f}, {g2:+.3f}), so the first step is "
              f"−0.1 × gradient = ({-0.1 * g1:+.4f}, {-0.1 * g2:+.4f})")
        for k in (0, 1, 2, 5, 10, 20, 40, 60):
            w1, w2, L = path[k]
            print(f"     step {k:2d}:  w = ({w1:+.3f}, {w2:+.3f})   L = {L:.4f}")
    EXPORT["landscape"] = {"roots": r(roots), "paths": {k: r(v) for k, v in out.items()}}


# =============================================================================
# 3. Batch, mini-batch and stochastic gradient descent
# =============================================================================
def make_regression_data(n: int = 1000, seed: int = 7):
    """A small synthetic dataset: y = 3x + 1, plus noise."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 2.0, n)
    y = 3.0 * x + 1.0 + rng.normal(0.0, 1.0, n)
    return x, y


def mse_loss(w: float, b: float, x: np.ndarray, y: np.ndarray) -> float:
    """Mean of ½(prediction − target)² over the given examples."""
    return float(np.mean(0.5 * (w * x + b - y) ** 2))


def sgd_regression(x, y, batch_size: int, epochs: int, lr: float = 0.2, seed: int = 0, start=(0.0, 4.0)):
    """Fit y ≈ w·x + b. One *iteration* = one update from one batch. One *epoch* = one pass over all the data."""
    rng = np.random.default_rng(seed)
    n = len(x)
    w, b = start
    path = [(w, b, mse_loss(w, b, x, y))]
    epoch_losses = []
    iterations = 0
    for _ in range(epochs):
        order = rng.permutation(n)                      # shuffle the data at the start of every epoch
        for i in range(0, n, batch_size):
            idx = order[i:i + batch_size]               # the examples in this batch
            error = w * x[idx] + b - y[idx]             # forward pass on the batch
            grad_w = np.mean(error * x[idx])            # gradient, averaged over the batch
            grad_b = np.mean(error)
            w, b = w - lr * grad_w, b - lr * grad_b     # one update = one iteration
            iterations += 1
            path.append((w, b, mse_loss(w, b, x, y)))
        epoch_losses.append(mse_loss(w, b, x, y))
    return path, epoch_losses, iterations


def part3_batches() -> None:
    heading("3. Batch vs. mini-batch vs. stochastic gradient descent  (1,000 examples, y = 3x + 1 + noise)")
    x, y = make_regression_data()
    # the exact least-squares answer, for reference
    A = np.stack([x, np.ones_like(x)], axis=1)
    w_best, b_best = np.linalg.lstsq(A, y, rcond=None)[0]
    print(f"   best possible fit: w = {w_best:.3f}, b = {b_best:.3f}, loss = {mse_loss(w_best, b_best, x, y):.4f}")
    print("   start: w = 0, b = 4;  learning rate 0.2;  3 epochs each\n")
    settings = [("batch", 1000), ("mini-batch", 100), ("stochastic", 1)]
    out = {}
    for name, bs in settings:
        path, epoch_losses, iterations = sgd_regression(x, y, batch_size=bs, epochs=3)
        per_epoch = len(x) // bs
        print(f"   {name:<11} batch size {bs:>4}  →  {per_epoch:>4} iterations per epoch, {iterations:>4} in 3 epochs;"
              f"  loss after each epoch: " + ", ".join(f"{v:.4f}" for v in epoch_losses))
        out[name] = path
    print("\n   The first 40 updates of each (this is what the episode animates):")
    for name, bs in settings:
        epochs_needed = math.ceil(40 / (len(x) // bs))
        p40 = sgd_regression(x, y, batch_size=bs, epochs=epochs_needed)[0][:41]
        out[name] = p40
        w, b, L = p40[40]
        print(f"   {name:<11} examples read: {40 * bs:>6}   after 40 updates: w = {w:.3f}, b = {b:.3f}, loss = {L:.4f}")
    # how noisy is a gradient estimate? spread of the w-gradient at the start point, over many random batches
    rng = np.random.default_rng(1)
    print("\n   How noisy is the gradient estimate at the starting point (∂L/∂w from 2,000 random batches)?")
    full = np.mean((0.0 * x + 4.0 - y) * x)
    for bs in (1, 10, 100, 1000):
        est = []
        for _ in range(2000):
            idx = rng.choice(len(x), bs, replace=False)
            est.append(np.mean((0.0 * x[idx] + 4.0 - y[idx]) * x[idx]))
        print(f"     batch size {bs:>4}: mean {np.mean(est):+.3f}, standard deviation {np.std(est):.3f}   (true value {full:+.3f})")
    EXPORT["batches"] = {"best": r([w_best, b_best, mse_loss(w_best, b_best, x, y)]),
                         "H": r([np.mean(x * x), np.mean(x), 1.0], 5),
                         "paths": {k: r(v) for k, v in out.items()},
                         "sample": r(np.stack([x[:60], y[:60]], axis=1).tolist(), 3)}


# =============================================================================
# 4. Underfitting, overfitting and regularisation
# =============================================================================
def true_function(x):
    return np.sin(2 * np.pi * x)


def make_curve_data(seed: int = 3):
    """12 noisy training points and 12 noisy validation points from the same underlying curve."""
    rng = np.random.default_rng(seed)
    x_train = np.linspace(0.0, 1.0, 12)
    y_train = true_function(x_train) + rng.normal(0.0, 0.25, 12)
    x_val = np.sort(rng.uniform(0.0, 1.0, 12))
    y_val = true_function(x_val) + rng.normal(0.0, 0.25, 12)
    return x_train, y_train, x_val, y_val


def poly_features(x: np.ndarray, degree: int) -> np.ndarray:
    """Columns 1, x, x², …, x^degree (x is first rescaled to −1…1, which keeps the arithmetic stable)."""
    return np.stack([(2 * x - 1) ** k for k in range(degree + 1)], axis=1)


def fit_polynomial(x, y, degree: int, weight_decay: float = 0.0) -> np.ndarray:
    """Least-squares polynomial fit. With weight_decay > 0 the loss gets an extra penalty λ·Σw² (L2)."""
    A = poly_features(x, degree)
    penalty = weight_decay * np.eye(degree + 1)
    penalty[0, 0] = 0.0                                   # do not penalise the constant term (the bias)
    return np.linalg.solve(A.T @ A + penalty, A.T @ y)


def poly_predict(coeffs: np.ndarray, x: np.ndarray) -> np.ndarray:
    return poly_features(x, len(coeffs) - 1) @ coeffs


def mse(pred, target) -> float:
    return float(np.mean((pred - target) ** 2))


def train_mlp(x_train, y_train, x_val, y_val, epochs: int = 2000, weight_decay: float = 0.0,
              dropout: float = 0.0, seed: int = 0, every: int = 10):
    """A small network (1 → 64 → 64 → 1, tanh) trained on 12 points; returns train/validation loss curves."""
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(1, 64), nn.Tanh(), nn.Dropout(dropout),
                        nn.Linear(64, 64), nn.Tanh(), nn.Dropout(dropout), nn.Linear(64, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=weight_decay)
    xt, yt = torch.tensor(x_train)[:, None], torch.tensor(y_train)[:, None]
    xv, yv = torch.tensor(x_val)[:, None], torch.tensor(y_val)[:, None]
    curve = []
    for epoch in range(epochs + 1):
        if epoch % every == 0:
            net.eval()                                    # evaluation mode: dropout switched off
            with torch.no_grad():
                curve.append((epoch, ((net(xt) - yt) ** 2).mean().item(), ((net(xv) - yv) ** 2).mean().item()))
        net.train()                                       # training mode: dropout switched on
        loss = ((net(xt) - yt) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    return curve, net


def part4_overfitting() -> None:
    heading("4. Underfitting and overfitting: 12 noisy training points from y = sin(2πx)")
    x_train, y_train, x_val, y_val = make_curve_data()
    grid = np.linspace(0.0, 1.0, 101)
    print("   Polynomial fits of increasing flexibility (mean squared error):")
    print("   degree   parameters   training loss   validation loss")
    table = []
    for degree in range(0, 12):
        c = fit_polynomial(x_train, y_train, degree)
        tr, va = mse(poly_predict(c, x_train), y_train), mse(poly_predict(c, x_val), y_val)
        table.append((degree, tr, va))
    best_degree = min(table, key=lambda t: t[2])[0]
    for degree, tr, va in table:
        note = {1: "  ← a straight line: underfits", 3: "  ← follows the trend",
                11: "  ← passes through all 12 points: overfits"}.get(degree, "")
        note += "  ← lowest validation loss" if degree == best_degree else ""
        print(f"   {degree:6d}   {degree + 1:10d}   {tr:13.4f}   {va:15.4f}{note}")
    curves = {}
    for degree in (1, 3, 11):
        curves[str(degree)] = poly_predict(fit_polynomial(x_train, y_train, degree), grid)
    lam = 1e-3
    c_wd = fit_polynomial(x_train, y_train, 11, weight_decay=lam)
    c_11 = fit_polynomial(x_train, y_train, 11)
    curves["11wd"] = poly_predict(c_wd, grid)
    print(f"\n   Degree 11 again, with weight decay (L2 penalty λ = {lam}):")
    print(f"     training loss {mse(poly_predict(c_wd, x_train), y_train):.4f},  "
          f"validation loss {mse(poly_predict(c_wd, x_val), y_val):.4f}   "
          f"(without: {table[11][1]:.4f} / {table[11][2]:.4f})")
    print(f"     largest |weight| without weight decay: {np.abs(c_11).max():.1f};  with: {np.abs(c_wd).max():.2f}")

    print("\n   A small neural network (1 → 64 → 64 → 1, 4,353 parameters) trained on the same 12 points:")
    runs = {"plain": dict(), "weight decay 2.0": dict(weight_decay=2.0), "dropout 0.2": dict(dropout=0.2)}
    mlp = {}
    for name, kw in runs.items():
        curve, net = train_mlp(x_train, y_train, x_val, y_val, **kw)
        mlp[name] = curve
        best = min(curve, key=lambda t: t[2])
        print(f"\n     {name}:")
        for ep, tr, va in curve:
            if ep in (0, 100, 200, 300, 500, 1000, 2000):
                print(f"       epoch {ep:4d}:  training loss {tr:.4f}   validation loss {va:.4f}")
        print(f"       lowest validation loss {best[2]:.4f} at epoch {best[0]}  ← where early stopping would stop")
        with torch.no_grad():
            curves["mlp " + name] = net(torch.tensor(grid)[:, None])[:, 0].numpy()
    EXPORT["fit"] = {"train": r(np.stack([x_train, y_train], 1).tolist()), "val": r(np.stack([x_val, y_val], 1).tolist()),
                     "table": r(table), "curves": {k: r(np.clip(v, -9, 9)) for k, v in curves.items()},
                     "mlp": {k: r(v, 5) for k, v in mlp.items()}}


# =============================================================================
# 5. Weight initialisation; vanishing and exploding gradients
# =============================================================================
def part5_init_and_gradients() -> None:
    heading("5a. Why not start every weight at zero? Symmetry.")
    zeros = tuple(torch.zeros_like(p, requires_grad=True) for p in tinynet_parameters())
    history, (W1, b1, W2, b2) = train_tinynet(steps=20, lr=0.1, params=zeros)
    print("   TinyNet started with every parameter = 0, after 20 steps:")
    print(f"     hidden neuron 1: weights {[round(v, 4) for v in W1[0].tolist()]}, bias {b1[0].item():.4f}")
    print(f"     hidden neuron 2: weights {[round(v, 4) for v in W1[1].tolist()]}, bias {b1[1].item():.4f}")
    print(f"     output weights:  {[round(v, 4) for v in W2[0].tolist()]}")
    print("   The two hidden neurons received identical gradients at every step, so they are still identical:")
    print("   the network behaves as if it had ONE hidden neuron. Random starting values break the tie.")
    assert torch.allclose(W1[0], W1[1]) and torch.allclose(W2[0, 0], W2[0, 1])
    EXPORT["zeros"] = {"W1": r(W1.tolist()), "b1": r(b1.tolist()), "W2": r(W2.tolist())}

    heading("5b. Why the SCALE of the random starting weights matters (10 ReLU layers, 256 neurons each)")
    width, depth = 256, 10
    print("   Size of the signal (root-mean-square activation) after each layer, for three starting scales.")
    print("   Weights are drawn from a normal distribution with the given standard deviation; n = 256 inputs per neuron.")
    scales = {"too small: std = 0.5·√(2/n)": 0.5 * math.sqrt(2 / width),
              "He/Kaiming: std = √(2/n)": math.sqrt(2 / width),
              "too large: std = 2·√(2/n)": 2.0 * math.sqrt(2 / width)}
    sig = {}
    for name, std in scales.items():
        torch.manual_seed(0)
        h = torch.randn(512, width)
        rms = [h.pow(2).mean().sqrt().item()]
        for _ in range(depth):
            W = torch.randn(width, width) * std
            h = torch.relu(h @ W.T)
            rms.append(h.pow(2).mean().sqrt().item())
        sig[name] = rms
        print(f"     {name:<30}", "  ".join(f"{v:9.4f}" for v in rms))
    torch.manual_seed(0)
    h = torch.randn(512, width)
    rms = [h.pow(2).mean().sqrt().item()]
    for _ in range(depth):
        W = torch.randn(width, width) * math.sqrt(2 / (width + width))     # Xavier/Glorot: std = √(2/(n_in + n_out))
        h = torch.tanh(h @ W.T)
        rms.append(h.pow(2).mean().sqrt().item())
    print(f"     {'Xavier/Glorot with tanh layers':<30}", "  ".join(f"{v:9.4f}" for v in rms))
    EXPORT["signal"] = {"rms": [r(v, 5) for v in sig.values()], "xavier_tanh": r(rms, 5)}

    heading("5c. Vanishing gradients: the chain rule multiplies one factor per layer")
    print("   The sigmoid's slope σ′(z) = σ(z)(1 − σ(z)) is at most 0.25 (at z = 0).")
    for n in (1, 2, 3, 5, 10, 20):
        print(f"     0.25^{n:<2} = {0.25 ** n:.10f}")
    print("   And factors above 1 explode instead:")
    for n in (10, 20, 50):
        print(f"     1.5^{n:<2} = {1.5 ** n:,.1f}")

    print("\n   Measured: gradient size in each layer of a 10-layer network (width 64), one backward pass.")
    print("   (mean |∂L/∂w| over the layer's weights; layer 1 is next to the input)")

    def layer_gradients(activation: str) -> list[float]:
        torch.manual_seed(0)
        layers = []
        for _ in range(10):
            lin = nn.Linear(64, 64)
            if activation == "sigmoid":
                nn.init.xavier_normal_(lin.weight)          # Xavier/Glorot initialisation
            else:
                nn.init.kaiming_normal_(lin.weight, nonlinearity="relu")   # He/Kaiming initialisation
            nn.init.zeros_(lin.bias)
            layers += [lin, nn.Sigmoid() if activation == "sigmoid" else nn.ReLU()]
        net = nn.Sequential(*layers, nn.Linear(64, 1))
        x = torch.randn(256, 64)
        target = torch.randn(256, 1)
        loss = ((net(x) - target) ** 2).mean()
        loss.backward()
        return [m.weight.grad.abs().mean().item() for m in net if isinstance(m, nn.Linear)][:10]

    g_sig, g_relu = layer_gradients("sigmoid"), layer_gradients("relu")
    print("   layer      sigmoid          ReLU")
    for i, (a, b) in enumerate(zip(g_sig, g_relu), 1):
        print(f"   {i:5d}   {a:12.3e}   {b:11.3e}")
    print(f"   sigmoid: layer 10 / layer 1 = {g_sig[9] / g_sig[0]:,.0f}×     ReLU: layer 10 / layer 1 = {g_relu[9] / g_relu[0]:.2f}×")
    EXPORT["layergrads"] = {"sigmoid": [float(f"{v:.4e}") for v in g_sig], "relu": [float(f"{v:.4e}") for v in g_relu]}

    print("\n   Gradient clipping: if the gradient's overall length exceeds a limit, scale it down to the limit.")
    g = torch.tensor([30.0, -40.0])
    clipped = g * min(1.0, 1.0 / g.norm().item())
    print(f"     gradient {g.tolist()} has length {g.norm().item():.0f};  clipped to length 1 → {clipped.tolist()}")


# =============================================================================
# 6. SGD vs. momentum vs. Adam vs. AdamW in a narrow valley
# =============================================================================
def valley(w: torch.Tensor) -> torch.Tensor:
    """A narrow valley: gentle along w₁, fifty times steeper across w₂."""
    return 0.5 * (w[0] ** 2 + 50.0 * w[1] ** 2)


VALLEY_START = (-4.0, 1.0)


def run_optimizer(make_optimizer, steps: int = 80):
    w = torch.tensor(VALLEY_START, requires_grad=True)
    opt = make_optimizer([w])
    path = [(w[0].item(), w[1].item(), valley(w).item())]
    for _ in range(steps):
        loss = valley(w)
        opt.zero_grad()
        loss.backward()
        opt.step()
        path.append((w[0].item(), w[1].item(), valley(w).item()))
    return path


def adam_by_hand(steps: int = 3, lr: float = 0.3, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
    """The Adam update written out, one line per equation on screen."""
    w = np.array(VALLEY_START)
    m = np.zeros(2)                                   # running average of gradients         ("momentum")
    v = np.zeros(2)                                   # running average of squared gradients ("scale")
    rows = []
    for t in range(1, steps + 1):
        g = np.array([w[0], 50.0 * w[1]])             # the gradient of the valley function
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g ** 2
        m_hat = m / (1 - beta1 ** t)                  # bias correction: m and v start at zero,
        v_hat = v / (1 - beta2 ** t)                  # so early averages are too small
        w = w - lr * m_hat / (np.sqrt(v_hat) + eps)   # per-parameter step
        rows.append((t, g.copy(), m.copy(), v.copy(), m_hat.copy(), v_hat.copy(), w.copy()))
    return rows


def part6_optimizers() -> None:
    heading("6. Optimizers in a narrow valley: L(w₁, w₂) = ½(w₁² + 50·w₂²), start (−4, 1)")
    optimizers = {
        "SGD (plain gradient descent), lr 0.035": lambda p: torch.optim.SGD(p, lr=0.035),
        "SGD + momentum 0.9, lr 0.01":            lambda p: torch.optim.SGD(p, lr=0.01, momentum=0.9),
        "Adam, lr 0.3":                           lambda p: torch.optim.Adam(p, lr=0.3),
        "AdamW, lr 0.3, weight decay 0.01":       lambda p: torch.optim.AdamW(p, lr=0.3, weight_decay=0.01),
    }
    out = {}
    print("   loss after …                                step 0     step 10     step 20     step 40     step 60     step 80")
    for name, make in optimizers.items():
        path = run_optimizer(make)
        out[name.split(",")[0].split(" (")[0]] = path
        print(f"   {name:<40}" + "  ".join(f"{path[k][2]:10.5f}" for k in (0, 10, 20, 40, 60, 80)))
    print("\n   First steps of plain gradient descent (it zig-zags across the valley: watch the sign of w₂):")
    for k in range(0, 6):
        w1, w2, L = out["SGD"][k]
        print(f"     step {k}: w = ({w1:+.3f}, {w2:+.3f})  L = {L:.3f}")

    print("\n   Adam by hand, first three steps (β₁ = 0.9, β₂ = 0.999, ε = 1e-8, lr = 0.3):")
    rows = adam_by_hand()
    for t, g, m, v, m_hat, v_hat, w in rows:
        print(f"     t = {t}: g = ({g[0]:+.3f}, {g[1]:+.3f})  m = ({m[0]:+.4f}, {m[1]:+.4f})  v = ({v[0]:.5f}, {v[1]:.5f})")
        print(f"            m̂ = ({m_hat[0]:+.3f}, {m_hat[1]:+.3f})  v̂ = ({v_hat[0]:.3f}, {v_hat[1]:.3f})  →  w = ({w[0]:+.4f}, {w[1]:+.4f})")
    torch_path = out["Adam"]
    for t, *_, w in rows:
        assert abs(w[0] - torch_path[t][0]) < 1e-9 and abs(w[1] - torch_path[t][1]) < 1e-9
    print("   ✓ the hand-written equations match torch.optim.Adam exactly")
    g0 = rows[0][1]
    print(f"   Note the first step: the gradients were {g0[0]:+.0f} and {g0[1]:+.0f} — fifty times apart in size —")
    print(f"   yet both parameters moved by the same amount, the learning rate 0.3. That is the per-parameter step size.")

    print("\n   Adam with L2 inside the gradient vs. AdamW (decoupled weight decay), one weight w = 2, gradient 0.001, λ = 0.1, lr = 0.1:")
    for name, cls in (("Adam + L2 penalty", torch.optim.Adam), ("AdamW            ", torch.optim.AdamW)):
        w = torch.tensor([2.0], requires_grad=True)
        opt = cls([w], lr=0.1, weight_decay=0.1)
        (0.001 * w).sum().backward()
        opt.step()
        print(f"     {name}: w 2.0000 → {w.item():.4f}")
    print("     AdamW shrinks the weight by exactly lr·λ·w = 0.1 × 0.1 × 2 = 0.02 and then takes the Adam step (0.1).")
    print("     In plain Adam the penalty passes through the division by √v̂, which rescales it away.")
    EXPORT["optim"] = {k: r(v, 5) for k, v in out.items()}


# =============================================================================
if __name__ == "__main__":
    part1_tinynet()
    part2_learning_rate()
    part2b_landscape()
    part3_batches()
    part4_overfitting()
    part5_init_and_gradients()
    part6_optimizers()
    if "--export" in sys.argv:
        path = sys.argv[sys.argv.index("--export") + 1]
        with open(path, "w") as f:
            json.dump(EXPORT, f)
        print(f"\narrays for the animation written to {path}")
