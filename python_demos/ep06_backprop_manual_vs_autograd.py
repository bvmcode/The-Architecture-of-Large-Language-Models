"""
Episode 6 — Backpropagation: how neural networks learn.

Three ways to get the gradient of TinyNet's loss, and a check that they agree:

  1. NUDGING   change one parameter by a tiny amount, rerun the forward pass,
               and divide (change in loss) by (change in parameter)
  2. BY HAND   backpropagation: the chain rule, one local derivative at a time
  3. PYTORCH   automatic differentiation: loss.backward()

Then:

  4. one gradient-descent update   w ← w − η · ∂L/∂w   and the new loss
  5. the softmax + cross-entropy gradient  p − y  on the next-token example

TinyNet: 2 inputs → 2 hidden neurons (sigmoid) → 1 linear output, L = ½(ŷ − y)²

Run:  .venv/bin/python python_demos/ep06_backprop_manual_vs_autograd.py
"""
import math

import torch

torch.set_default_dtype(torch.float64)   # avoid float32 round-off in the printed digits

# ----------------------------------------------------------------------------
# TinyNet's numbers (the same ones as in episodes 4 and 5)
# ----------------------------------------------------------------------------
x = [1.0, 2.0]                        # input
W1 = [[0.5, -0.3], [0.8, 0.2]]        # hidden-layer weights: W1[j][i] goes from input i to hidden neuron j
b1 = [0.1, -0.2]                      # hidden-layer biases
W2 = [0.6, 0.9]                       # output-layer weights (one per hidden neuron)
b2 = 0.1                              # output-layer bias
y = 2.0                               # target
lr = 0.1                              # learning rate, η


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))


def forward(W1, b1, W2, b2):
    """Forward pass in plain Python. Returns every intermediate value."""
    z1 = [W1[j][0] * x[0] + W1[j][1] * x[1] + b1[j] for j in range(2)]   # weighted sums
    a1 = [sigmoid(z) for z in z1]                                        # hidden activations
    y_hat = W2[0] * a1[0] + W2[1] * a1[1] + b2                           # prediction (linear output)
    loss = 0.5 * (y_hat - y) ** 2                                        # L = ½(ŷ − y)²
    return z1, a1, y_hat, loss


z1, a1, y_hat, loss = forward(W1, b1, W2, b2)
print("=" * 74)
print("Forward pass")
print("=" * 74)
print(f"  z1    = [{z1[0]:.4f}, {z1[1]:.4f}]")
print(f"  a1    = [{a1[0]:.4f}, {a1[1]:.4f}]")
print(f"  y_hat = {y_hat:.4f}      target y = {y}")
print(f"  loss  = ½(ŷ − y)² = {loss:.4f}")

# ----------------------------------------------------------------------------
# 1. Numerical gradient: nudge each of the 9 parameters in turn
# ----------------------------------------------------------------------------
print()
print("=" * 74)
print("1. Nudge one parameter, rerun the forward pass, watch the loss")
print("=" * 74)
h = 0.001                             # the size of the nudge

# the experiment shown in the episode: the first output weight, 0.6 → 0.601
_, _, y_hat_n, loss_n = forward(W1, b1, [W2[0] + h, W2[1]], b2)
print(f"  W2[0]: {W2[0]:.3f} → {W2[0] + h:.3f}")
print(f"  y_hat: {y_hat:.4f} → {y_hat_n:.4f}")
print(f"  loss : {loss:.6f} → {loss_n:.6f}   (change {loss_n - loss:+.6f})")
print(f"  change in loss / change in weight = {loss_n - loss:.6f} / {h} = {(loss_n - loss) / h:.3f}")


def numerical_gradients(h=1e-6):
    """One extra pair of forward passes PER PARAMETER (a centred difference:
    nudge up, nudge down, divide by the distance between the two)."""
    def loss_with(name, idx, delta):
        W1n = [row[:] for row in W1]
        b1n, W2n, b2n = b1[:], W2[:], b2
        if name == "W1":
            W1n[idx[0]][idx[1]] += delta
        elif name == "b1":
            b1n[idx] += delta
        elif name == "W2":
            W2n[idx] += delta
        else:
            b2n += delta
        return forward(W1n, b1n, W2n, b2n)[3]

    def d(name, idx=None):
        return (loss_with(name, idx, +h) - loss_with(name, idx, -h)) / (2 * h)

    return {
        "W1": [[d("W1", (j, i)) for i in range(2)] for j in range(2)],
        "b1": [d("b1", j) for j in range(2)],
        "W2": [d("W2", j) for j in range(2)],
        "b2": d("b2"),
    }


num = numerical_gradients()
print("\n  all nine, by nudging (18 extra forward passes):")
print(f"    dL/dW1 = [[{num['W1'][0][0]:.4f}, {num['W1'][0][1]:.4f}], [{num['W1'][1][0]:.4f}, {num['W1'][1][1]:.4f}]]")
print(f"    dL/db1 = [{num['b1'][0]:.4f}, {num['b1'][1]:.4f}]")
print(f"    dL/dW2 = [{num['W2'][0]:.4f}, {num['W2'][1]:.4f}]")
print(f"    dL/db2 = {num['b2']:.4f}")

# ----------------------------------------------------------------------------
# 2. Backpropagation by hand: the chain rule, right to left
# ----------------------------------------------------------------------------
print()
print("=" * 74)
print("2. Backpropagation by hand (the chain rule, right to left)")
print("=" * 74)

# Step 1 — the loss.  L = ½(ŷ − y)²  →  ∂L/∂ŷ = ½ · 2 · (ŷ − y) = ŷ − y
dL_dyhat = y_hat - y
print(f"  step 1  dL/dŷ  = ŷ − y = {y_hat:.3f} − {y:.0f} = {dL_dyhat:.3f}")

# Step 2 — the output layer.  ŷ = w1·a1 + w2·a2 + b
#   local derivatives:  ∂ŷ/∂w1 = a1,  ∂ŷ/∂w2 = a2,  ∂ŷ/∂b = 1
dL_dW2 = [dL_dyhat * a1[0], dL_dyhat * a1[1]]      # ∂L/∂ŷ · ∂ŷ/∂w
dL_db2 = dL_dyhat * 1.0                            # ∂L/∂ŷ · ∂ŷ/∂b
print(f"  step 2  dL/dW2 = dL/dŷ · a1 = [{dL_dyhat:.3f}·{a1[0]:.3f}, {dL_dyhat:.3f}·{a1[1]:.3f}]"
      f" = [{dL_dW2[0]:.3f}, {dL_dW2[1]:.3f}]")
print(f"          dL/db2 = dL/dŷ · 1  = {dL_db2:.3f}")

# Step 3 — back to the hidden activations.  local derivative:  ∂ŷ/∂a1 = w1,  ∂ŷ/∂a2 = w2
dL_da1 = [dL_dyhat * W2[0], dL_dyhat * W2[1]]      # ∂L/∂ŷ · ∂ŷ/∂a
print(f"  step 3  dL/da1 = dL/dŷ · W2 = [{dL_dyhat:.3f}·{W2[0]}, {dL_dyhat:.3f}·{W2[1]}]"
      f" = [{dL_da1[0]:.3f}, {dL_da1[1]:.3f}]")

# Step 4 — through the sigmoid.  a = σ(z)  →  local derivative  ∂a/∂z = σ'(z) = σ(z)(1 − σ(z)) = a(1 − a)
sigma_prime = [a1[0] * (1 - a1[0]), a1[1] * (1 - a1[1])]
dL_dz1 = [dL_da1[0] * sigma_prime[0], dL_da1[1] * sigma_prime[1]]   # ∂L/∂a · ∂a/∂z
print(f"  step 4  σ'(z1) = a1(1 − a1) = [{a1[0]:.3f}·{1 - a1[0]:.3f}, {a1[1]:.3f}·{1 - a1[1]:.3f}]"
      f" = [{sigma_prime[0]:.3f}, {sigma_prime[1]:.3f}]")
print(f"          dL/dz1 = dL/da1 · σ'(z1) = [{dL_dz1[0]:.3f}, {dL_dz1[1]:.3f}]"
      f"     (unrounded: [{dL_dz1[0]:.4f}, {dL_dz1[1]:.4f}])")

# Step 5 — the first layer.  z1[j] = W1[j][0]·x[0] + W1[j][1]·x[1] + b1[j]
#   local derivatives:  ∂z1[j]/∂W1[j][i] = x[i],  ∂z1[j]/∂b1[j] = 1
dL_dW1 = [[dL_dz1[j] * x[i] for i in range(2)] for j in range(2)]   # ∂L/∂z · ∂z/∂w
dL_db1 = [dL_dz1[0] * 1.0, dL_dz1[1] * 1.0]                         # ∂L/∂z · ∂z/∂b
print(f"  step 5  dL/dW1 = dL/dz1 · xᵀ = [[{dL_dW1[0][0]:.3f}, {dL_dW1[0][1]:.3f}],"
      f" [{dL_dW1[1][0]:.3f}, {dL_dW1[1][1]:.3f}]]")
print(f"          dL/db1 = dL/dz1 · 1  = [{dL_db1[0]:.3f}, {dL_db1[1]:.3f}]")

# One first-layer weight written out as the full chain of four local derivatives:
#   ∂L/∂w11 = ∂L/∂ŷ · ∂ŷ/∂a1 · ∂a1/∂z1 · ∂z1/∂w11
chain = dL_dyhat * W2[0] * sigma_prime[0] * x[0]
print(f"\n  full chain for W1[0][0]:  dL/dŷ · dŷ/da1 · da1/dz1 · dz1/dw"
      f" = ({dL_dyhat:.3f})({W2[0]})({sigma_prime[0]:.2f})({x[0]:.0f}) = {chain:.3f}")
assert abs(chain - dL_dW1[0][0]) < 1e-12

# The sigmoid's derivative, checked by nudging z:
for z in (0.0, 1.0):
    slope = (sigmoid(z + 1e-6) - sigmoid(z - 1e-6)) / 2e-6
    assert abs(slope - sigmoid(z) * (1 - sigmoid(z))) < 1e-9
print("  ✓ σ'(z) = σ(z)(1 − σ(z)) agrees with nudging z   (σ'(0) = 0.25, σ'(1) = "
      f"{sigmoid(1.0) * (1 - sigmoid(1.0)):.3f})")

# ----------------------------------------------------------------------------
# 3. PyTorch autograd
# ----------------------------------------------------------------------------
print()
print("=" * 74)
print("3. PyTorch autograd: loss.backward()")
print("=" * 74)


def tinynet_autograd():
    x = torch.tensor([1.0, 2.0])
    W1 = torch.tensor([[0.5, -0.3], [0.8, 0.2]], requires_grad=True)
    b1 = torch.tensor([0.1, -0.2], requires_grad=True)
    W2 = torch.tensor([[0.6, 0.9]], requires_grad=True)
    b2 = torch.tensor([0.1], requires_grad=True)

    z1 = W1 @ x + b1             # the forward pass is recorded
    a1 = torch.sigmoid(z1)
    y_hat = W2 @ a1 + b2
    loss = (0.5 * (y_hat - 2.0) ** 2).sum()

    loss.backward()              # the chain rule, in reverse

    # the graph PyTorch recorded during the forward pass, read backward from the loss
    node, names = loss.grad_fn, []
    while node is not None:
        names.append(type(node).__name__)
        nxt = [f for f, _ in node.next_functions if f is not None and type(f).__name__ != "AccumulateGrad"]
        node = nxt[0] if nxt else None

    return names, W1.grad, b1.grad, W2.grad, b2.grad


names, W1_grad, b1_grad, W2_grad, b2_grad = tinynet_autograd()
print("  recorded graph, from the loss backward:")
print("    " + " → ".join(names))
print(f"  W1.grad = {[[round(v, 4) for v in row] for row in W1_grad.tolist()]}")
print(f"  b1.grad = {[round(v, 4) for v in b1_grad.tolist()]}")
print(f"  W2.grad = {[round(v, 4) for v in W2_grad[0].tolist()]}")
print(f"  b2.grad = {round(b2_grad.item(), 4)}")

# --- all three methods must agree
print("\n  parameter   nudging     by hand     autograd")
rows = [
    ("W1[0][0]", num["W1"][0][0], dL_dW1[0][0], W1_grad[0, 0].item()),
    ("W1[0][1]", num["W1"][0][1], dL_dW1[0][1], W1_grad[0, 1].item()),
    ("W1[1][0]", num["W1"][1][0], dL_dW1[1][0], W1_grad[1, 0].item()),
    ("W1[1][1]", num["W1"][1][1], dL_dW1[1][1], W1_grad[1, 1].item()),
    ("b1[0]", num["b1"][0], dL_db1[0], b1_grad[0].item()),
    ("b1[1]", num["b1"][1], dL_db1[1], b1_grad[1].item()),
    ("W2[0]", num["W2"][0], dL_dW2[0], W2_grad[0, 0].item()),
    ("W2[1]", num["W2"][1], dL_dW2[1], W2_grad[0, 1].item()),
    ("b2", num["b2"], dL_db2, b2_grad.item()),
]
for name, n_, m_, a_ in rows:
    print(f"  {name:9s}  {n_:9.4f}   {m_:9.4f}   {a_:9.4f}")
    assert abs(m_ - a_) < 1e-12, name          # by hand == autograd (to machine precision)
    assert abs(n_ - a_) < 1e-6, name           # nudging agrees to the accuracy of the nudge
print("  ✓ all three methods agree")

# the canonical values quoted in the episode
assert [round(v, 3) for v in dL_dW2] == [-0.471, -0.689] and round(dL_db2, 3) == -0.942
assert [round(v, 3) for v in dL_da1] == [-0.565, -0.848]
assert [round(v, 3) for v in sigma_prime] == [0.25, 0.197]
assert [round(v, 3) for v in dL_dz1] == [-0.141, -0.167]
assert [[round(v, 3) for v in r] for r in dL_dW1] == [[-0.141, -0.283], [-0.167, -0.333]]

# ----------------------------------------------------------------------------
# 4. One gradient-descent update:  parameter ← parameter − η · gradient
# ----------------------------------------------------------------------------
print()
print("=" * 74)
print(f"4. One update with learning rate η = {lr}:  w ← w − η · dL/dw")
print("=" * 74)
W1_new = [[W1[j][i] - lr * dL_dW1[j][i] for i in range(2)] for j in range(2)]
b1_new = [b1[j] - lr * dL_db1[j] for j in range(2)]
W2_new = [W2[j] - lr * dL_dW2[j] for j in range(2)]
b2_new = b2 - lr * dL_db2
print(f"  W2[0]: {W2[0]} − {lr}·({dL_dW2[0]:.3f}) = {W2_new[0]:.3f}")
print(f"  W1 = [[{W1_new[0][0]:.3f}, {W1_new[0][1]:.3f}], [{W1_new[1][0]:.3f}, {W1_new[1][1]:.3f}]]")
print(f"  b1 = [{b1_new[0]:.3f}, {b1_new[1]:.3f}]")
print(f"  W2 = [{W2_new[0]:.3f}, {W2_new[1]:.3f}]")
print(f"  b2 = {b2_new:.3f}")
_, a1_new, y_hat_new, loss_new = forward(W1_new, b1_new, W2_new, b2_new)
print(f"  hidden activations [{a1[0]:.3f}, {a1[1]:.3f}] → [{a1_new[0]:.3f}, {a1_new[1]:.3f}]")
print(f"  prediction {y_hat:.3f} → {y_hat_new:.3f}   (target {y})")
print(f"  loss       {loss:.3f} → {loss_new:.3f}")
assert round(y_hat_new, 3) == 1.258 and round(loss_new, 3) == 0.275
# changing only the one weight from the nudging experiment (the point that moves on the loss curve)
print(f"  (changing W2[0] alone to {W2_new[0]:.3f} would give loss {forward(W1, b1, [W2_new[0], W2[1]], b2)[3]:.3f})")

# ----------------------------------------------------------------------------
# 5. Softmax + cross-entropy: the gradient with respect to the logits is p − y
# ----------------------------------------------------------------------------
print()
print("=" * 74)
print("5. Softmax + cross-entropy on 'The cat sat on the ___' (illustrative logits)")
print("=" * 74)
candidates = [" mat", " floor", " sofa", " roof", " moon"]
logits = torch.tensor([3.2, 2.1, 1.4, 0.3, -1.0], requires_grad=True)
target = 0                                           # the correct next token is ' mat'

p = torch.softmax(logits, dim=0)                     # probabilities
ce = -torch.log(p[target])                           # L = −ln p(correct)
ce.backward()                                        # autograd: dL/d(logits)

one_hot = torch.zeros(5)
one_hot[target] = 1.0                                # 1 for the correct token, 0 elsewhere
by_formula = p.detach() - one_hot                    # p − y

print(f"  loss = −ln({p[target].item():.3f}) = {ce.item():.3f}")
print("  token      logit    p        y    p − y    autograd")
for i, tok in enumerate(candidates):
    print(f"  {tok!r:9s} {logits[i].item():5.1f}   {p[i].item():.3f}    {one_hot[i].item():.0f}   "
          f"{by_formula[i].item():+.3f}   {logits.grad[i].item():+.3f}")
assert torch.allclose(logits.grad, by_formula, atol=1e-12)
assert [round(v, 3) for v in by_formula.tolist()] == [-0.362, 0.212, 0.105, 0.035, 0.010]
print("  ✓ autograd's gradient equals p − y")
