"""
Episode 3 — the anatomy of a neural network, in plain Python.

An artificial neuron is a small formula with two steps:

    1. the weighted sum     z = w1*x1 + w2*x2 + ... + b      (z = w · x + b)
    2. the activation       a = f(z)                         (here f is the sigmoid)

This program
    1. builds one neuron from scratch and reproduces the worked example of the
       episode:  x = [1, 2],  w = [0.8, 0.2],  b = -0.2   ->   z = 1.0,  a = 0.731
    2. turns the "dials" (one weight, then the bias) and shows how the output moves
    3. builds a fully connected layer as nothing more than a loop over neurons
    4. counts the parameters of fully connected networks, and checks the count
       against PyTorch's nn.Linear layers  (3-4-2 -> 26,  TinyNet 2-2-1 -> 9)
    5. prints the answers to the episode's review questions and exercise

Parts 1-3 use no libraries at all. Only the cross-check in part 4 needs PyTorch.

Run:  python python_demos/ep03_single_neuron.py
"""
from __future__ import annotations

import math


# ----------------------------------------------------------------------------
# One neuron
# ----------------------------------------------------------------------------
def sigmoid(z):
    """Squash any number into the range 0..1."""
    return 1 / (1 + math.exp(-z))


def weighted_sum(x, w, b):
    """z = w1*x1 + w2*x2 + ... + b"""
    z = b
    for w_i, x_i in zip(w, x):
        z += w_i * x_i
    return z


def neuron(x, w, b):
    """Weighted sum, then activation."""
    z = weighted_sum(x, w, b)
    return sigmoid(z)


# ----------------------------------------------------------------------------
# A fully connected layer = a loop over neurons
# ----------------------------------------------------------------------------
def dense_layer(x, W, b):
    """Every neuron in the layer sees the SAME inputs x.
    W[j] is the list of weights of neuron j, b[j] is its bias."""
    return [neuron(x, W[j], b[j]) for j in range(len(W))]


# ----------------------------------------------------------------------------
# Counting parameters
# ----------------------------------------------------------------------------
def count_parameters(layer_sizes):
    """Parameters of a fully connected network, e.g. layer_sizes = [3, 4, 2].
    Each layer has (inputs x outputs) weights and one bias per output."""
    total = 0
    for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:]):
        weights = n_in * n_out
        biases = n_out
        total += weights + biases
    return total


def count_parameters_torch(layer_sizes):
    """The same count, read off real PyTorch nn.Linear layers."""
    import torch.nn as nn
    layers = [nn.Linear(n_in, n_out) for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:])]
    return sum(p.numel() for layer in layers for p in layer.parameters())


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 72)
    print("1. One neuron, step by step")
    print("=" * 72)
    # the worked example of the episode (it is hidden neuron 2 of the course's TinyNet)
    x = [1.0, 2.0]        # inputs
    w = [0.8, 0.2]        # weights
    b = -0.2              # bias
    z = weighted_sum(x, w, b)
    a = neuron(x, w, b)

    products = [w_i * x_i for w_i, x_i in zip(w, x)]
    print(f"  inputs   x = {x}")
    print(f"  weights  w = {w}")
    print(f"  bias     b = {b}")
    print(f"  step 1  multiply:  {w[0]} * {x[0]} = {products[0]:.1f}    {w[1]} * {x[1]} = {products[1]:.1f}")
    print(f"  step 2  add:       {products[0]:.1f} + {products[1]:.1f} = {sum(products):.1f}"
          f"    then the bias:  {sum(products):.1f} + ({b}) = {sum(products) + b:.1f}")
    print(f"  step 3  sigmoid:   e^(-z) = {math.exp(-z):.3f}    1 + e^(-z) = {1 + math.exp(-z):.3f}"
          f"    1 / {1 + math.exp(-z):.3f} = {sigmoid(z):.3f}")
    print(f"weighted sum  z = {z:.1f}")
    print(f"activation    a = {a:.3f}")
    assert abs(z - 1.0) < 1e-12 and round(a, 3) == 0.731

    print("\n  the sigmoid squashes any number into 0..1:")
    for zz in (-40.0, -6.0, -4.0, -1.0, 0.0, 1.0, 3.0, 4.0, 6.0, 1_000_000.0):
        print(f"    sigmoid({zz:>10}) = {sigmoid(zz):.3f}")

    print("\n" + "=" * 72)
    print("2. Turning the dials (the inputs stay x = [1, 2])")
    print("=" * 72)
    print("  changing the first weight w1   (w2 = 0.2, b = -0.2):")
    for w1 in (2.0, 0.8, 0.0, -0.8):
        zz = weighted_sum(x, [w1, 0.2], -0.2)
        print(f"    w1 = {w1:5.1f}   ->   z = {zz:5.2f}   ->   a = {sigmoid(zz):.3f}")
    print("  changing the bias b            (w = [0.8, 0.2]):")
    for bb in (1.8, -0.2, -2.2):
        zz = weighted_sum(x, w, bb)
        print(f"    b  = {bb:5.1f}   ->   z = {zz:5.2f}   ->   a = {sigmoid(zz):.3f}")

    print("\n" + "=" * 72)
    print("3. A fully connected layer is a loop over neurons")
    print("=" * 72)
    # the hidden layer of TinyNet: 2 inputs -> 2 neurons
    W1 = [[0.5, -0.3],     # weights of hidden neuron 1
          [0.8, 0.2]]      # weights of hidden neuron 2  (the neuron from part 1)
    b1 = [0.1, -0.2]
    for j in range(len(W1)):
        print(f"  neuron {j + 1}:  w = {str(W1[j]):12s} b = {b1[j]:4.1f}   ->   z = {weighted_sum(x, W1[j], b1[j]):.3f}"
              f"   a = {neuron(x, W1[j], b1[j]):.3f}")
    print(f"  layer output = {[round(v, 3) for v in dense_layer(x, W1, b1)]}")

    print("\n" + "=" * 72)
    print("4. Counting parameters:  weights = inputs x outputs,  plus one bias per output")
    print("=" * 72)
    for name, sizes in (("3-4-2 network", [3, 4, 2]), ("TinyNet 2-2-1", [2, 2, 1])):
        parts = [f"({n_in}*{n_out} + {n_out})" for n_in, n_out in zip(sizes[:-1], sizes[1:])]
        ours, torch_count = count_parameters(sizes), count_parameters_torch(sizes)
        print(f"  {name}:  {' + '.join(parts)} = {ours}     nn.Linear says {torch_count}")
        assert ours == torch_count
    assert count_parameters([3, 4, 2]) == 26 and count_parameters([2, 2, 1]) == 9
    print("  ✓ our count matches torch.nn.Linear")

    # where this lives in an LLM: the feed-forward part of each GPT-2 small layer
    # is a fully connected network 768 -> 3072 -> 768
    ff = count_parameters([768, 3072, 768])
    print(f"\n  GPT-2 small, feed-forward part of ONE layer (768 -> 3072 -> 768): {ff:,} parameters")
    print(f"  hidden neurons in the feed-forward parts of all 12 layers: 12 * 3072 = {12 * 3072:,}")
    print(f"  feed-forward parameters in all 12 layers: {12 * ff:,}  (of about 124 million in the whole model)")

    print("\n" + "=" * 72)
    print("5. Answers to the review questions and the exercise")
    print("=" * 72)
    zq = weighted_sum([3.0, 1.0], [0.5, -1.0], 0.5)
    print(f"  review question 2:  x = [3, 1], w = [0.5, -1], b = 0.5   ->   z = {zq:.1f},  a = {sigmoid(zq):.3f}")
    print(f"  review question 4:  a 4-3-2 network has (4*3 + 3) + (3*2 + 2) = {count_parameters([4, 3, 2])} parameters")
    ze = weighted_sum([2.0, -1.0], w, b)
    print(f"  exercise 1:         x = [2, -1], w = {w}, b = {b}   ->   z = {ze:.1f},  a = {sigmoid(ze):.3f}")
