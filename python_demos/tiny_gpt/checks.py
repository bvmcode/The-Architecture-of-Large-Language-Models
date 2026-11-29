"""
tiny_gpt/checks.py — is our hand-written model really doing what we claim?

Episode 15 of "The Architecture of Large Language Models".

Part A connects PyTorch's autograd back to the backpropagation of Episodes 5-6:
  A1. the loss is -ln p(correct), averaged over all positions (by hand vs F.cross_entropy)
  A2. the gradient of the loss with respect to the logits, by hand:
          dL/dlogits = (softmax(logits) - one_hot(targets)) / N
      equals what loss.backward() computes
  A3. one more step of the chain rule, by hand: dL/dW_head = (dL/dlogits)^T · h
      (the same "error times the layer's input" rule as dL/dW2 in Episode 6)
  A4. nudging one weight deep inside the model and watching the loss
      (the numerical gradient from Episode 6) agrees with autograd

Part B checks our written-out layers against PyTorch's reference implementations.
PyTorch's built-in attention is used ONLY here, as a referee:
  B1. one head of attention  vs  F.scaled_dot_product_attention(..., is_causal=True)
  B2. our whole CausalSelfAttention  vs  nn.MultiheadAttention with the same weights
  B3. our LayerNorm  vs  nn.LayerNorm
  B4. causality: changing a later character never changes an earlier prediction

    .venv/bin/python python_demos/tiny_gpt/checks.py        (writes results/checks.json)
"""
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import CausalSelfAttention, GPTConfig, LayerNorm, TinyGPT
from train import get_batch, load_data

HERE = Path(__file__).resolve().parent
torch.manual_seed(0)
report = {}

text, tokenizer, train_data, val_data = load_data()
ckpt_path = HERE / "results" / "checkpoint.pt"
if ckpt_path.exists():                       # use the trained model when there is one
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = GPTConfig(**ckpt["config"])
    model = TinyGPT(cfg)
    model.load_state_dict(ckpt["model"])
    which = "trained checkpoint"
else:
    cfg = GPTConfig(vocab_size=tokenizer.vocab_size)
    model = TinyGPT(cfg)
    which = "random weights"
print(f"model: {which}, {sum(p.numel() for p in model.parameters()):,} parameters\n")

B, T, V = 4, 32, cfg.vocab_size
N = B * T                                    # number of predictions in the batch
xb, yb = get_batch(val_data, B, T, "cpu")

# ============================================================== Part A: backprop
print("PART A — autograd is the chain rule of Episode 6")

# remember the input of the output projection (the final hidden states h)
kept = {}
hook = model.head.register_forward_hook(lambda mod, inp, out: kept.update(h=inp[0].detach()))
logits, loss = model(xb, yb)      # forward pass
logits.retain_grad()              # keep dL/dlogits for us to see
model.zero_grad()
loss.backward()                   # backpropagation, by autograd
hook.remove()

# A1. the loss by hand
probs = torch.softmax(logits.detach(), dim=-1)                 # (B, T, V)
p_correct = probs.view(N, V)[torch.arange(N), yb.view(N)]      # (N,) probability of each right answer
loss_by_hand = -torch.log(p_correct).mean()
print(f"A1  loss by hand, mean of -ln p(correct): {loss_by_hand.item():.6f}    F.cross_entropy: {loss.item():.6f}")
assert torch.allclose(loss_by_hand, loss, atol=1e-5)

# A2. the gradient at the logits, by hand
probs = torch.softmax(logits.detach(), dim=-1)    # (B, T, V)
one_hot = F.one_hot(yb, V).float()                # (B, T, V)
grad_by_hand = (probs - one_hot) / N              # N = B * T
diff = (grad_by_hand - logits.grad).abs().max()
diff_logits = diff.item()
print(f"A2  dL/dlogits = (softmax - one_hot) / N   with N = {N}")
print(f"    largest difference from autograd over {logits.grad.numel():,} numbers: {diff_logits:.2e}")
assert torch.allclose(grad_by_hand, logits.grad, atol=1e-7)

# show it for one position: the five likeliest characters, plus the target if it is not among them
n = 5                                                          # position inside sequence 0
ctx = tokenizer.decode(xb[0, : n + 1].tolist())
target = yb[0, n].item()
order = torch.argsort(probs[0, n], descending=True).tolist()
show = order[:5] if target in order[:5] else order[:4] + [target]
print(f"    one position: the model has read {ctx!r}; the correct next character is {tokenizer.decode([target])!r}")
print(f"    {'char':>6} {'p':>8} {'one-hot':>8} {'by hand':>12} {'autograd':>12}")
rows = []
for i in show:
    row = {"char": tokenizer.decode([i]), "p": probs[0, n, i].item(), "one_hot": int(i == target),
           "by_hand": grad_by_hand[0, n, i].item(), "autograd": logits.grad[0, n, i].item()}
    rows.append(row)
    print(f"    {row['char']!r:>6} {row['p']:>8.4f} {row['one_hot']:>8d} {row['by_hand']:>+12.6f} {row['autograd']:>+12.6f}")
report["logit_gradient"] = {"B": B, "T": T, "N": N, "numbers_compared": logits.grad.numel(),
                            "max_abs_difference": diff_logits, "loss": loss.item(),
                            "loss_by_hand": loss_by_hand.item(), "context": ctx,
                            "target": tokenizer.decode([target]), "rows": rows, "model": which}

# A3. one more step back: the weights of the output projection
h = kept["h"]                                                  # (B, T, d_model)
W_grad_by_hand = grad_by_hand.view(N, V).T @ h.view(N, -1)     # (V, d_model): error^T · input
diff_head = (W_grad_by_hand - model.head.weight.grad).abs().max().item()
print(f"A3  dL/dW_head = (dL/dlogits)^T · h   shape {tuple(W_grad_by_hand.shape)}"
      f"   largest difference from autograd: {diff_head:.2e}")
assert torch.allclose(W_grad_by_hand, model.head.weight.grad, atol=1e-6)
report["head_weight_gradient"] = {"shape": list(W_grad_by_hand.shape), "max_abs_difference": diff_head}

# A4. nudge one weight in the first block and watch the loss (float64 for a clean difference)
model64 = TinyGPT(cfg).double()
model64.load_state_dict(model.state_dict())
w = model64.blocks[0].attn.W_Q.weight                          # a matrix in the first attention layer
_, loss64 = model64(xb, yb)
model64.zero_grad()
loss64.backward()
i, j, eps = 3, 7, 1e-5
with torch.no_grad():
    w[i, j] += eps                          # nudge up
    loss_up = model64(xb, yb)[1].item()
    w[i, j] -= 2 * eps                      # nudge down
    loss_down = model64(xb, yb)[1].item()
    w[i, j] += eps                          # put it back
numerical = (loss_up - loss_down) / (2 * eps)
print(f"A4  nudge W_Q[{i},{j}] of block 1 by ±{eps}:  (L+ - L-) / 2eps = {numerical:+.8f}"
      f"    autograd: {w.grad[i, j].item():+.8f}")
assert abs(numerical - w.grad[i, j].item()) < 1e-7
report["nudge_one_weight"] = {"weight": f"blocks[0].attn.W_Q.weight[{i},{j}]", "eps": eps,
                              "numerical": numerical, "autograd": w.grad[i, j].item()}

# ====================================================== Part B: reference checks
print("\nPART B — our layers against PyTorch's own")
attn = model.blocks[0].attn
x = torch.randn(2, 16, cfg.d_model)
Tx = x.shape[1]

# B1. one step at a time, against the reference attention function
with torch.no_grad():
    q, k, v = attn.split_heads(attn.W_Q(x)), attn.split_heads(attn.W_K(x)), attn.split_heads(attn.W_V(x))
    scores = q @ k.transpose(-2, -1) / math.sqrt(attn.d_head)
    scores = scores.masked_fill(attn.mask[:Tx, :Tx] == 0, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    ours = weights @ v
    reference = F.scaled_dot_product_attention(q, k, v, is_causal=True)
d1 = (ours - reference).abs().max().item()
print(f"B1  softmax(QK^T/sqrt(d_k) + mask) V   vs F.scaled_dot_product_attention: max difference {d1:.2e}")
assert torch.allclose(ours, reference, atol=1e-5)
upper = torch.triu(torch.ones(Tx, Tx), diagonal=1).bool()
future_weight = weights[..., upper].abs().max().item()
row_sum_err = (weights.sum(-1) - 1).abs().max().item()
print(f"    largest attention weight on a future token: {future_weight:.1f}     rows sum to 1 within {row_sum_err:.1e}")
assert future_weight == 0.0

# B2. the whole module against nn.MultiheadAttention carrying the same weights
ref = nn.MultiheadAttention(cfg.d_model, cfg.n_heads, bias=True, batch_first=True)
with torch.no_grad():
    ref.in_proj_weight.copy_(torch.cat([attn.W_Q.weight, attn.W_K.weight, attn.W_V.weight]))
    ref.in_proj_bias.zero_()
    ref.out_proj.weight.copy_(attn.W_O.weight)
    ref.out_proj.bias.copy_(attn.W_O.bias)
    ref_out, _ = ref(x, x, x, attn_mask=upper, need_weights=False)   # True = may NOT look
    our_out = attn(x)
d2 = (our_out - ref_out).abs().max().item()
print(f"B2  CausalSelfAttention                vs nn.MultiheadAttention:          max difference {d2:.2e}")
assert torch.allclose(our_out, ref_out, atol=1e-4)

# B3. layer normalization
ln, ref_ln = LayerNorm(cfg.d_model), nn.LayerNorm(cfg.d_model)
with torch.no_grad():
    ln.gamma.uniform_(0.5, 1.5); ln.beta.uniform_(-0.5, 0.5)
    ref_ln.weight.copy_(ln.gamma); ref_ln.bias.copy_(ln.beta)
    d3 = (ln(x) - ref_ln(x)).abs().max().item()
print(f"B3  LayerNorm                          vs nn.LayerNorm:                   max difference {d3:.2e}")
assert d3 < 1e-5

# B4. causality of the whole model: edit the LAST character, earlier predictions must not move
with torch.no_grad():
    a = xb[:1].clone()
    b = a.clone()
    b[0, -1] = (b[0, -1] + 1) % V
    la, lb = model(a)[0], model(b)[0]
d_before = (la[0, :-1] - lb[0, :-1]).abs().max().item()
d_last = (la[0, -1] - lb[0, -1]).abs().max().item()
print(f"B4  change the last character: earlier logits move by {d_before:.1e}, the last position's by {d_last:.2f}")
assert d_before == 0.0 and d_last > 0

report["reference_checks"] = {"attention_vs_sdpa": d1, "future_attention_weight": future_weight,
                              "module_vs_nn_multihead": d2, "layernorm_vs_nn": d3,
                              "causality_earlier_logits_change": d_before, "causality_last_logits_change": d_last}
(HERE / "results").mkdir(exist_ok=True)
(HERE / "results" / "checks.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
print("\nAll checks passed.  (results/checks.json)")
