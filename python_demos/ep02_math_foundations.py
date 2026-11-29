"""
Episode 2 — The Mathematics You Need to Understand Neural Networks.

This program reproduces every number shown in the episode, in the same order:

     1. scalars, vectors, matrices, tensors and their shapes
     2. vector addition and scaling
     3. the dot product (step by step, and as a similarity score)
     4. matrix x vector (one dot product per row) and a matrix as a transformation
     5. matrix x matrix and the shape rule
     6. the transpose, and why the attention formula needs it (Q K^T)
     7. functions
     8. exponents, the number e, and logarithms
     9. derivatives: numerical nudge vs. the exact rule vs. PyTorch autograd
    10. partial derivatives and the gradient
    11. the chain rule
    12. a probability distribution
    13. optimization: a tiny gradient-descent loop

Run:  python python_demos/ep02_math_foundations.py

Every section ends with `assert` statements, so if the program finishes
without an error, every number in the episode has been checked.
"""
from __future__ import annotations

import math

import numpy as np
import torch

torch.set_default_dtype(torch.float64)        # avoid float32 round-off in printed values
torch.set_printoptions(precision=4, sci_mode=False)
np.set_printoptions(precision=4, suppress=True)


def heading(title: str) -> None:
    print("\n" + "=" * 72 + f"\n{title}\n" + "=" * 72)


# ----------------------------------------------------------------------------
# 1. Scalars, vectors, matrices, tensors — and their shapes
# ----------------------------------------------------------------------------
def shapes() -> dict:
    scalar = torch.tensor(0.5)                               # one number
    vector = torch.tensor([0.2, -1.3, 0.7, 0.5])             # an ordered list: 4 dimensions
    matrix = torch.tensor([[1.0, 0.0, 2.0],
                           [0.0, 3.0, 1.0]])                 # a grid: 2 rows x 3 columns
    tensor = torch.zeros(2, 3, 4)                            # a block: 2 x 3 x 4
    # Sizes inside GPT-2 small (Radford et al., 2019): every token is a vector of 768 numbers.
    d_model = 768
    embedding = torch.zeros(d_model)                         # one token's embedding
    batch = torch.zeros(2, 5, d_model)                       # 2 sentences x 5 tokens x 768 numbers
    return {"scalar": scalar, "vector": vector, "matrix": matrix, "tensor": tensor,
            "embedding": embedding, "batch": batch}


# ----------------------------------------------------------------------------
# 2. Vector addition and scaling
# ----------------------------------------------------------------------------
A2 = torch.tensor([3.0, 1.0])
B2 = torch.tensor([1.0, 2.0])


def vector_ops() -> dict:
    return {"a": A2, "b": B2,
            "a_plus_b": A2 + B2,          # add matching entries          -> [4, 3]
            "two_a": 2 * A2}              # multiply every entry by 2     -> [6, 2]


# ----------------------------------------------------------------------------
# 3. The dot product
# ----------------------------------------------------------------------------
A3 = [2.0, 1.0, 3.0]
B3 = [4.0, -1.0, 2.0]


def dot_by_hand(a: list[float], b: list[float]) -> tuple[list[float], float]:
    """Multiply matching entries, then add the results."""
    assert len(a) == len(b), "the two vectors must have the same length"
    products = [ai * bi for ai, bi in zip(a, b)]
    return products, sum(products)


def dot_as_similarity() -> dict:
    """The same arrow a = [3, 1] against three arrows of equal length."""
    a = torch.tensor([3.0, 1.0])
    return {
        "same direction": torch.dot(a, torch.tensor([3.0, 1.0])).item(),       #  10
        "right angle": torch.dot(a, torch.tensor([-1.0, 3.0])).item(),         #   0
        "opposite direction": torch.dot(a, torch.tensor([-3.0, -1.0])).item(), # -10
    }


# ----------------------------------------------------------------------------
# 4. Matrix x vector
# ----------------------------------------------------------------------------
A_MV = torch.tensor([[2.0, 0.0, 1.0],
                     [1.0, 3.0, -1.0]])        # shape (2, 3)
X_MV = torch.tensor([1.0, 2.0, 3.0])           # shape (3,)


def matvec_by_hand(A: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """One dot product per ROW of the matrix."""
    rows, cols = A.shape
    assert cols == x.shape[0], "columns of the matrix must equal entries of the vector"
    return torch.stack([torch.dot(A[r], x) for r in range(rows)])


STRETCH = torch.tensor([[2.0, 0.0],
                        [0.0, 1.0]])           # doubles the first coordinate
ROTATE = torch.tensor([[0.0, -1.0],
                       [1.0, 0.0]])            # a quarter turn, counter-clockwise
V_T = torch.tensor([2.0, 1.0])


# ----------------------------------------------------------------------------
# 5. Matrix x matrix and the shape rule
# ----------------------------------------------------------------------------
A_MM = torch.tensor([[1.0, 0.0, 2.0],
                     [0.0, 3.0, 1.0]])         # shape (2, 3)
B_MM = torch.tensor([[2.0, 1.0],
                     [1.0, 0.0],
                     [3.0, 2.0]])              # shape (3, 2)


def matmul_by_hand(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Entry (i, j) of the result = row i of A  dot  column j of B."""
    (n, k), (k2, m) = A.shape, B.shape
    assert k == k2, f"inner dimensions must match: {tuple(A.shape)} x {tuple(B.shape)}"
    C = torch.zeros(n, m)
    for i in range(n):
        for j in range(m):
            C[i, j] = torch.dot(A[i, :], B[:, j])
    return C


# ----------------------------------------------------------------------------
# 6. Transpose — and Q K^T from the attention formula (Episode 9)
#    Q and K are the course's "tiny attention" example: one row per token.
# ----------------------------------------------------------------------------
Q = torch.tensor([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])   # shape (3, 2)
K = torch.tensor([[1.0, 1.0], [0.0, 2.0], [2.0, 0.0]])   # shape (3, 2)


# ----------------------------------------------------------------------------
# 7. Functions      8. Exponents, e and logarithms
# ----------------------------------------------------------------------------
def f(x):
    """The squaring function used throughout the episode: f(x) = x²."""
    return x ** 2


# ----------------------------------------------------------------------------
# 9. Derivatives
# ----------------------------------------------------------------------------
def numerical_derivative(fn, x: float, h: float = 0.001) -> float:
    """Nudge the input by h and see how much the output changes, per unit of nudge."""
    return (fn(x + h) - fn(x)) / h


def df_dx(x: float) -> float:
    """The exact rule for f(x) = x²:  df/dx = 2x."""
    return 2 * x


# ----------------------------------------------------------------------------
# 10. Partial derivatives:  f(x, y) = x · y
# ----------------------------------------------------------------------------
def f2(x, y):
    return x * y


# ----------------------------------------------------------------------------
# 11. The chain rule:  u = g(x) = 2x,   y = f(u) = u²
# ----------------------------------------------------------------------------
def g(x):
    return 2 * x


# ----------------------------------------------------------------------------
# 12. A probability distribution (the course's illustrative next-token example)
# ----------------------------------------------------------------------------
CANDIDATES = [" mat", " floor", " sofa", " roof", " moon"]
LOGITS = [3.2, 2.1, 1.4, 0.3, -1.0]            # illustrative scores, NOT from a real model


def softmax(scores: list[float]) -> list[float]:
    """Preview of Episode 5: e^score makes every score positive; dividing by the total makes them sum to 1."""
    exps = [math.exp(s) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


# ----------------------------------------------------------------------------
# 13. Optimization: gradient descent on f(x) = x²
# ----------------------------------------------------------------------------
def gradient_descent(x: float = 4.0, step_size: float = 0.25, steps: int = 6) -> list[tuple[int, float, float, float]]:
    """Repeat:  new x = x − step_size × slope.   Returns (step, x, slope, f(x)) for every step."""
    history = []
    for step in range(steps + 1):
        slope = df_dx(x)                       # which way is uphill, and how steep?
        history.append((step, x, slope, f(x)))
        x = x - step_size * slope              # step DOWNHILL: against the slope
    return history


# ============================================================================
if __name__ == "__main__":
    heading("1. Scalars, vectors, matrices, tensors — and their shapes")
    s = shapes()
    print(f"  scalar  {s['scalar'].item():<28} shape {tuple(s['scalar'].shape)}   (a single number)")
    print(f"  vector  {str(s['vector'].tolist()):<28} shape {tuple(s['vector'].shape)}  (4 dimensions)")
    print(f"  matrix  {str(s['matrix'].tolist()):<28} shape {tuple(s['matrix'].shape)}  (2 rows x 3 columns)")
    print(f"  tensor  a block of zeros{'':<12} shape {tuple(s['tensor'].shape)}")
    print(f"  one token's embedding in GPT-2 small: shape {tuple(s['embedding'].shape)}")
    print(f"  a batch of 2 sentences x 5 tokens:    shape {tuple(s['batch'].shape)}")
    assert s["vector"].shape == (4,) and s["matrix"].shape == (2, 3) and s["tensor"].shape == (2, 3, 4)
    assert s["batch"].shape == (2, 5, 768)

    heading("2. Vector addition and scaling")
    v = vector_ops()
    print(f"  a = {v['a'].tolist()}    b = {v['b'].tolist()}")
    print(f"  a + b = {v['a_plus_b'].tolist()}        (add matching entries: 3+1, 1+2)")
    print(f"  2 * a = {v['two_a'].tolist()}        (multiply every entry by 2)")
    assert v["a_plus_b"].tolist() == [4.0, 3.0] and v["two_a"].tolist() == [6.0, 2.0]

    heading("3. The dot product")
    products, total = dot_by_hand(A3, B3)
    print(f"  a = {A3}    b = {B3}")
    print("  multiply matching entries: " + ",  ".join(f"{a:g} x {b:g} = {p:g}" for a, b, p in zip(A3, B3, products)))
    print(f"  add the results: {' + '.join(f'({p:g})' for p in products)} = {total:g}")
    print(f"  torch.dot gives the same: {torch.dot(torch.tensor(A3), torch.tensor(B3)).item():g}")
    assert products == [8.0, -1.0, 6.0] and total == 13.0
    assert torch.dot(torch.tensor(A3), torch.tensor(B3)).item() == 13.0
    print("  the dot product as a similarity score, a = [3, 1] against an arrow of the same length:")
    sim = dot_as_similarity()
    for name, val in sim.items():
        print(f"    {name:<19} a · b = {val:g}")
    assert list(sim.values()) == [10.0, 0.0, -10.0]

    heading("4. Matrix x vector — one dot product per row")
    y = matvec_by_hand(A_MV, X_MV)
    print(f"  A = {A_MV.tolist()}   shape {tuple(A_MV.shape)}")
    print(f"  x = {X_MV.tolist()}                   shape {tuple(X_MV.shape)}")
    for r in range(A_MV.shape[0]):
        terms = " + ".join(f"({a:g} x {b:g})" for a, b in zip(A_MV[r].tolist(), X_MV.tolist()))
        print(f"    row {r + 1}: {terms} = {y[r].item():g}")
    print(f"  A @ x = {(A_MV @ X_MV).tolist()}            shape {tuple((A_MV @ X_MV).shape)}")
    assert y.tolist() == [5.0, 4.0] and torch.equal(y, A_MV @ X_MV)
    print("  a matrix as a transformation of the arrow v = [2, 1]:")
    print(f"    stretch {STRETCH.tolist()} @ v = {(STRETCH @ V_T).tolist()}")
    print(f"    rotate  {ROTATE.tolist()} @ v = {(ROTATE @ V_T).tolist()}")
    assert (STRETCH @ V_T).tolist() == [4.0, 1.0] and (ROTATE @ V_T).tolist() == [-1.0, 2.0]

    heading("5. Matrix x matrix — rows meet columns")
    C = matmul_by_hand(A_MM, B_MM)
    print(f"  A = {A_MM.tolist()}   shape {tuple(A_MM.shape)}")
    print(f"  B = {B_MM.tolist()}   shape {tuple(B_MM.shape)}")
    for i in range(2):
        for j in range(2):
            terms = " + ".join(f"({a:g} x {b:g})" for a, b in zip(A_MM[i, :].tolist(), B_MM[:, j].tolist()))
            print(f"    row {i + 1} of A · column {j + 1} of B: {terms} = {C[i, j].item():g}")
    print(f"  A @ B = {(A_MM @ B_MM).tolist()}   shape {tuple((A_MM @ B_MM).shape)}")
    print(f"  shape rule: {tuple(A_MM.shape)} x {tuple(B_MM.shape)} -> inner 3 = 3 match, result is the outer (2, 2)")
    assert C.tolist() == [[8.0, 5.0], [6.0, 2.0]] and torch.equal(C, A_MM @ B_MM)
    try:
        A_MM @ A_MM                                # (2, 3) x (2, 3): inner 3 != 2
        raise AssertionError("this multiplication should not be possible")
    except RuntimeError as err:
        print(f"  (2, 3) x (2, 3) is not defined — PyTorch refuses: {str(err).splitlines()[0]}")

    heading("6. Transpose, and Q K^T from the attention formula")
    print(f"  K   = {K.tolist()}   shape {tuple(K.shape)}")
    print(f"  K^T = {K.T.tolist()}     shape {tuple(K.T.shape)}   (rows became columns)")
    assert K.T.tolist() == [[1.0, 0.0, 2.0], [1.0, 2.0, 0.0]] and K.T.shape == (2, 3)
    try:
        Q @ K                                      # (3, 2) x (3, 2): inner 2 != 3
        raise AssertionError("this multiplication should not be possible")
    except RuntimeError:
        print(f"  Q @ K   : {tuple(Q.shape)} x {tuple(K.shape)} -> inner 2 and 3 do not match: not defined")
    scores = Q @ K.T
    print(f"  Q @ K^T : {tuple(Q.shape)} x {tuple(K.T.shape)} -> shape {tuple(scores.shape)}: one dot product per pair of tokens")
    print(f"  Q K^T = {scores.tolist()}")
    assert scores.tolist() == [[1.0, 0.0, 2.0], [2.0, 4.0, 0.0], [2.0, 2.0, 2.0]]

    heading("7. Functions: a machine that turns one number into another")
    for x in (3, -2, 1, 2):
        shown = f"({x})" if x < 0 else str(x)          # write (−2)², not −2²
        print(f"  f({x}) = {shown}² = {f(x)}")
    assert f(3) == 9

    heading("8. Exponents, the number e, and logarithms")
    print(f"  2³ = 2 x 2 x 2 = {2 ** 3}")
    print(f"  e = {math.e:.5f}")
    for x in (0, 1, 2, -1, 3.2):
        print(f"  e^{x:<4} = {math.exp(x):.4f}")
    print(f"  ln(e²) = ln({math.exp(2):.3f}) = {math.log(math.exp(2)):.3f}     (the logarithm undoes the exponential)")
    print(f"  e^(ln 5) = {math.exp(math.log(5)):.3f}                (and the other way round)")
    assert 2 ** 3 == 8 and round(math.e, 3) == 2.718
    assert round(math.exp(2), 3) == 7.389 and round(math.exp(-1), 3) == 0.368 and round(math.exp(3.2), 2) == 24.53
    assert abs(math.log(math.exp(2)) - 2) < 1e-12
    print("  logarithms tame tiny probabilities:")
    for p, name in ((1e-3, "one in a thousand"), (1e-6, "one in a million"), (1e-9, "one in a billion")):
        print(f"    p = {p:<8g} ({name:<17})  ln p = {math.log(p):8.3f}")
    assert [round(math.log(p), 1) for p in (1e-3, 1e-6, 1e-9)] == [-6.9, -13.8, -20.7]

    heading("9. Derivatives: f(x) = x² at x = 3")
    x0, h = 3.0, 0.001
    print(f"  f({x0:g}) = {f(x0):g}")
    print(f"  nudge the input by {h}:  f({x0 + h:g}) = {f(x0 + h):.6f}")
    print(f"  the output changed by {f(x0 + h) - f(x0):.6f}  ->  {(f(x0 + h) - f(x0)) / h:.3f} times the nudge")
    print(f"  exact rule df/dx = 2x  ->  {df_dx(x0):g}")
    xt = torch.tensor(x0, requires_grad=True)
    f(xt).backward()                               # PyTorch works the derivative out automatically
    print(f"  PyTorch autograd       ->  {xt.grad.item():g}")
    assert round(f(x0 + h), 6) == 9.006001 and round(numerical_derivative(f, x0, h), 3) == 6.001
    assert df_dx(x0) == 6.0 and xt.grad.item() == 6.0
    print("  the slope at other points:  " + ",  ".join(f"x = {x:g}: {df_dx(x):g}" for x in (-3.0, 0.0, 3.0)))
    print("  smaller nudges get closer to the exact slope:")
    for hh in (0.1, 0.01, 0.001, 0.0001):
        print(f"    h = {hh:<7g} (f(3 + h) − f(3)) / h = {numerical_derivative(f, x0, hh):.4f}")

    heading("10. Partial derivatives: f(x, y) = x · y at x = 3, y = 2")
    x0, y0 = 3.0, 2.0
    print(f"  f({x0:g}, {y0:g}) = {f2(x0, y0):g}")
    print(f"  nudge x only: f({x0 + h:g}, {y0:g}) = {f2(x0 + h, y0):.3f}  -> change {f2(x0 + h, y0) - f2(x0, y0):.3f}  -> ∂f/∂x = {(f2(x0 + h, y0) - f2(x0, y0)) / h:.3f}")
    print(f"  nudge y only: f({x0:g}, {y0 + h:g}) = {f2(x0, y0 + h):.3f}  -> change {f2(x0, y0 + h) - f2(x0, y0):.3f}  -> ∂f/∂y = {(f2(x0, y0 + h) - f2(x0, y0)) / h:.3f}")
    xt, yt = torch.tensor(x0, requires_grad=True), torch.tensor(y0, requires_grad=True)
    f2(xt, yt).backward()
    print(f"  the gradient (all partial derivatives together), from autograd: [{xt.grad.item():g}, {yt.grad.item():g}]")
    assert round(f2(x0 + h, y0), 3) == 6.002 and round(f2(x0, y0 + h), 3) == 6.003
    assert (xt.grad.item(), yt.grad.item()) == (2.0, 3.0)      # ∂f/∂x = y,  ∂f/∂y = x

    heading("11. The chain rule: u = 2x, y = u², at x = 3")
    x0 = 3.0
    u0 = g(x0)
    y0 = f(u0)
    du_dx = 2.0                 # the first machine doubles its input
    dy_du = df_dx(u0)           # the second machine squares: sensitivity 2u
    print(f"  forward:  x = {x0:g}  ->  u = 2x = {u0:g}  ->  y = u² = {y0:g}")
    print(f"  du/dx = {du_dx:g}      dy/du = 2u = {dy_du:g}")
    print(f"  chain rule: dy/dx = dy/du x du/dx = {dy_du:g} x {du_dx:g} = {dy_du * du_dx:g}")
    u1 = g(x0 + h)
    y1 = f(u1)
    print(f"  check with a nudge of {h}: u moves by {u1 - u0:.3f}, y moves by {y1 - y0:.6f}  ->  {(y1 - y0) / h:.3f} times the nudge")
    xt = torch.tensor(x0, requires_grad=True)
    f(g(xt)).backward()
    print(f"  PyTorch autograd: dy/dx = {xt.grad.item():g}")
    assert (u0, y0, dy_du, dy_du * du_dx) == (6.0, 36.0, 12.0, 24.0)
    assert round(u1 - u0, 3) == 0.002 and round(y1, 6) == 36.024004 and xt.grad.item() == 24.0

    heading("12. A probability distribution (illustrative next-token example)")
    probs = softmax(LOGITS)
    shown = [round(p, 3) for p in probs]
    print('  "The cat sat on the ___"')
    for tok, p in zip(CANDIDATES, shown):
        print(f"    {tok!r:<9} {p:.3f}  {'█' * round(p * 50)}")
    print(f"  every probability is between 0 and 1: {all(0 <= p <= 1 for p in probs)}")
    print(f"  they add up to {sum(shown):.3f}")
    assert shown == [0.638, 0.212, 0.105, 0.035, 0.010] and abs(sum(shown) - 1.0) < 1e-9
    assert abs(sum(probs) - 1.0) < 1e-12

    heading("13. Optimization: gradient descent on f(x) = x², starting at x = 4")
    print("  rule: new x = x − step_size x slope        (step_size = 0.25)")
    print("  step        x    slope     f(x)")
    hist = gradient_descent(x=4.0, step_size=0.25, steps=6)
    for step, x, slope, fx in hist:
        print(f"  {step:4d} {x:8.4f} {slope:8.4f} {fx:8.4f}")
    assert [x for _, x, _, _ in hist[:5]] == [4.0, 2.0, 1.0, 0.5, 0.25]
    assert [sl for _, _, sl, _ in hist[:3]] == [8.0, 4.0, 2.0]
    print("  x heads for 0, the bottom of the curve, where the slope is 0.")
    print("  Exercise: call gradient_descent(step_size=0.1) and gradient_descent(step_size=1.1) and compare:")
    for ss in (0.1, 1.1):
        xs = [round(x, 3) for _, x, _, _ in gradient_descent(step_size=ss, steps=5)]
        print(f"    step_size = {ss}: x = {xs}")

    print("\nAll checks passed: every number in Episode 2 is reproduced above.")
