"""
Episode 14 — Modern LLM Techniques and Advanced Architecture
=============================================================

Small, from-scratch PyTorch versions of the techniques in the episode. Every
number shown or spoken in the video is printed by this file.

The episode sorts the techniques into three boxes, and so does this file:

  0. Scaling laws ............ how loss falls with parameters, data and compute

  ARCHITECTURE of the base model
  1. Mixture of Experts ...... a router sends each token to the top-k experts
  2. Grouped-query attention . heads share keys and values -> smaller KV cache
  3. Blocked exact attention . the idea behind FlashAttention

  TRAINING and FINE-TUNING
  4. Preference loss ......... Direct Preference Optimization on toy numbers
  5. LoRA .................... freeze W, learn a low-rank update B·A

  DEPLOYMENT
  6. Quantization ............ 32-bit floats -> 8-bit / 4-bit integers + a scale
  7. Distillation ............ a student matches a teacher's soft targets
  8. Retrieval ............... cosine similarity picks documents for the prompt

Run:  .venv/bin/python python_demos/ep14_lora_and_quantization.py

Everything here is a TOY. Vectors, logits and documents are hand-made or
random and are labelled "illustrative" where they appear; nothing is the
output of a real language model.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(14)


def header(title: str) -> None:
    print("\n" + "=" * 76)
    print(title)
    print("=" * 76)


def fl(xs, d=3):
    """Format a 1-D tensor / list as rounded numbers."""
    return "[" + ", ".join(f"{float(v):.{d}f}" for v in xs) + "]"


# The reference model for sizes, used all through the course: GPT-2 small.
D_MODEL, N_LAYERS, N_HEADS, D_HEAD, CONTEXT = 768, 12, 12, 64, 1024
GPT2_SMALL_PARAMS = 124_439_808  # counted component by component in Episode 11


# =============================================================================
# 0. Scaling laws
# =============================================================================
header("0. Scaling laws — a power law, and a fixed compute budget")

# Kaplan et al. (2020) found that test loss falls as a POWER LAW in the number
# of parameters N (when data and training time are not the bottleneck):
#       L(N) is proportional to N ** (-alpha)
# In their experiments the exponent for parameters was about 0.076.
ALPHA_N = 0.076
print(f"power law  L(N) ∝ N^(-{ALPHA_N})   (exponent reported by Kaplan et al. 2020)")
print(f"   2x the parameters  -> loss x {2 ** -ALPHA_N:.3f}   ({(1 - 2 ** -ALPHA_N) * 100:.1f}% lower)")
print(f"  10x the parameters  -> loss x {10 ** -ALPHA_N:.3f}   ({(1 - 10 ** -ALPHA_N) * 100:.1f}% lower)")
print("  ILLUSTRATIVE curve (loss relative to a 1-million-parameter model):")
for exp in range(6, 11):
    n = 10 ** exp
    print(f"    N = 10^{exp:<2}  relative loss = {(n / 1e6) ** -ALPHA_N:.3f}")

# Hoffmann et al. (2022, "Chinchilla"): training compute is roughly proportional
# to (parameters N) x (training tokens D). For a FIXED budget C = N x D you can
# buy a big model trained briefly, or a small model trained for long.
# An ILLUSTRATIVE loss with one term that shrinks with N and one that shrinks
# with D shows why the best choice is in the middle. (Made-up constants.)
print("\nfixed compute budget C = N x D   (ILLUSTRATIVE loss, arbitrary units)")


def toy_loss(n: float, d: float) -> float:
    return 1.0 + 2.0 / n ** 0.3 + 2.0 / d ** 0.3


C_BUDGET = 100.0
for n in [1, 2.5, 5, 10, 20, 40, 100]:
    d = C_BUDGET / n
    print(f"    model size N = {n:>5}   data D = {d:>5.1f}   loss = {toy_loss(n, d):.3f}")
print("  -> lowest in the middle: model size and data must grow TOGETHER")

chin_params, chin_tokens = 70e9, 1.4e12
goph_params, goph_tokens = 280e9, 300e9
print("\nreported in Hoffmann et al. (2022):")
print(f"    Chinchilla: 70 billion parameters, 1.4 trillion tokens -> {chin_tokens / chin_params:.0f} tokens per parameter")
print(f"    Gopher:    280 billion parameters, 300 billion tokens  -> {goph_tokens / goph_params:.1f} tokens per parameter")


# =============================================================================
# 1. ARCHITECTURE — Mixture of Experts
# =============================================================================
header("1. Mixture of Experts — a router and top-k experts")


class FeedForward(nn.Module):
    """The ordinary feed-forward network of a transformer block (Episode 10)."""

    def __init__(self, d_model: int, d_hidden: int):
        super().__init__()
        self.up = nn.Linear(d_model, d_hidden)
        self.down = nn.Linear(d_hidden, d_model)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


class MoELayer(nn.Module):
    """
    Replaces ONE feed-forward network by `n_experts` of them plus a router.

        logits  h = W_r x                      (one score per expert)
        gates   g = softmax(h), keep the top-k, renormalise so they sum to 1
        output  y = sum over the chosen experts i of  g_i * Expert_i(x)
    """

    def __init__(self, d_model: int, d_hidden: int, n_experts: int, top_k: int):
        super().__init__()
        self.experts = nn.ModuleList(FeedForward(d_model, d_hidden) for _ in range(n_experts))
        self.router = nn.Linear(d_model, n_experts, bias=False)  # the matrix W_r
        self.top_k = top_k

    def forward(self, x):  # x: (T, d_model) — one vector per token
        logits = self.router(x)                               # (T, n_experts)
        probs = F.softmax(logits, dim=-1)                     # router probabilities
        top_p, top_i = probs.topk(self.top_k, dim=-1)         # (T, k) values and expert indices
        gates = top_p / top_p.sum(dim=-1, keepdim=True)       # renormalise the survivors
        out = torch.zeros_like(x)
        for t in range(x.shape[0]):                           # token by token, for clarity
            for g, i in zip(gates[t], top_i[t]):
                out[t] += g * self.experts[int(i)](x[t])      # ONLY the chosen experts run
        return out, probs, top_i, gates


# Where the parameters of one GPT-2 small block are (Episode 11 counted them):
attn_params = (D_MODEL * 3 * D_MODEL + 3 * D_MODEL) + (D_MODEL * D_MODEL + D_MODEL)     # W_Q, W_K, W_V + output projection
ffn_params = (D_MODEL * 4 * D_MODEL + 4 * D_MODEL) + (4 * D_MODEL * D_MODEL + D_MODEL)  # 768 -> 3072 -> 768
print(f"one GPT-2 small block: attention {attn_params:,} parameters, feed-forward {ffn_params:,}")
print(f"  -> the feed-forward network holds {ffn_params / (attn_params + ffn_params):.0%} of them (ignoring the two small norms)\n")

MOE_D, MOE_HID, MOE_E, MOE_K = 8, 32, 8, 2
moe = MoELayer(MOE_D, MOE_HID, MOE_E, MOE_K)
with torch.no_grad():
    moe.router.weight.mul_(4.0)  # an untrained router, scaled up so its choices are visibly different

tokens = ["The", " cat", " sat", " on", " the"]
x_tok = torch.randn(len(tokens), MOE_D)  # ILLUSTRATIVE token vectors (random, not from a model)
with torch.no_grad():
    y, probs, top_i, gates = moe(x_tok)

print(f"{MOE_E} experts, top-{MOE_K} routing, d_model = {MOE_D}  (untrained router: ILLUSTRATIVE numbers)\n")
for t, tok in enumerate(tokens):
    chosen = [int(i) + 1 for i in top_i[t]]
    print(f"  {tok!r:7} router probabilities {fl(probs[t], 2)}")
    print(f"          -> experts {chosen}  gates {fl(gates[t], 2)}")

usage = torch.bincount(top_i.flatten(), minlength=MOE_E).tolist()
print(f"\n  how many of the {len(tokens)} tokens each expert received: {usage}")
print("  (uneven on purpose: keeping this balanced is a real training problem)")

per_expert = sum(p.numel() for p in moe.experts[0].parameters())
all_experts = per_expert * MOE_E
router_p = moe.router.weight.numel()
print(f"\n  parameters in one expert:        {per_expert:,}")
print(f"  parameters in all {MOE_E} experts:     {all_experts:,}   (all must be kept in memory)")
print(f"  router parameters:               {router_p:,}")
print(f"  expert parameters used per token: {per_expert * MOE_K:,} = {MOE_K}/{MOE_E} = {MOE_K / MOE_E:.0%} of the expert parameters")


# =============================================================================
# 2. ARCHITECTURE — multi-head vs grouped-query vs multi-query attention
# =============================================================================
header("2. Multi-head, grouped-query and multi-query attention")


class GroupedQueryAttention(nn.Module):
    """
    Causal self-attention with `n_heads` query heads but only `n_kv_heads`
    key/value heads. Query heads in the same group share one K and one V.

        n_kv_heads == n_heads -> ordinary multi-head attention (Episode 10)
        n_kv_heads == 1       -> multi-query attention
        in between            -> grouped-query attention
    """

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int):
        super().__init__()
        assert n_heads % n_kv_heads == 0
        self.h, self.g, self.dh = n_heads, n_kv_heads, d_model // n_heads
        self.W_q = nn.Linear(d_model, n_heads * self.dh, bias=False)
        self.W_k = nn.Linear(d_model, n_kv_heads * self.dh, bias=False)   # smaller when heads share
        self.W_v = nn.Linear(d_model, n_kv_heads * self.dh, bias=False)   # smaller when heads share
        self.W_o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):  # x: (B, T, d_model)
        B, T, _ = x.shape
        q = self.W_q(x).view(B, T, self.h, self.dh).transpose(1, 2)   # (B, n_heads,    T, d_head)
        k = self.W_k(x).view(B, T, self.g, self.dh).transpose(1, 2)   # (B, n_kv_heads, T, d_head)  <- KV cache
        v = self.W_v(x).view(B, T, self.g, self.dh).transpose(1, 2)   # (B, n_kv_heads, T, d_head)  <- KV cache
        self.shapes = {"Q": tuple(q.shape), "K": tuple(k.shape), "V": tuple(v.shape)}
        rep = self.h // self.g
        k = k.repeat_interleave(rep, dim=1)                           # every query head finds its group's keys
        v = v.repeat_interleave(rep, dim=1)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dh)         # (B, n_heads, T, T)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        weights = F.softmax(scores.masked_fill(mask, float("-inf")), dim=-1)
        out = (weights @ v).transpose(1, 2).reshape(B, T, self.h * self.dh)
        return self.W_o(out)


x_seq = torch.randn(1, 16, D_MODEL)  # a short sequence, just to read the shapes
print(f"sizes borrowed from GPT-2 small: d_model {D_MODEL}, {N_HEADS} heads x {D_HEAD} dims, {N_LAYERS} layers, context {CONTEXT}")
print("(GPT-2 itself uses ordinary multi-head attention; the other two rows are 'what if')\n")
cache_values = {}
for name, n_kv in [("multi-head", 12), ("grouped-query", 4), ("multi-query", 1)]:
    attn = GroupedQueryAttention(D_MODEL, N_HEADS, n_kv)
    with torch.no_grad():
        out = attn(x_seq)
    kv_params = attn.W_k.weight.numel() + attn.W_v.weight.numel()
    # KV cache: for every layer, K and V for every token of the context
    cache = N_LAYERS * 2 * n_kv * CONTEXT * D_HEAD
    cache_values[name] = cache
    print(f"  {name:14} key/value heads = {n_kv:>2}")
    print(f"      Q {attn.shapes['Q']}   K {attn.shapes['K']}   V {attn.shapes['V']}   output {tuple(out.shape)}")
    print(f"      W_K and W_V parameters: {kv_params:,}")
    print(f"      KV cache, full {CONTEXT}-token context, {N_LAYERS} layers: "
          f"{cache:,} numbers = {cache * 4 / 2**20:.0f} MiB as 32-bit floats")
mh = cache_values["multi-head"]
print(f"\n  grouped-query cache is {mh / cache_values['grouped-query']:.0f}x smaller, "
      f"multi-query {mh / cache_values['multi-query']:.0f}x smaller")


# =============================================================================
# 3. ARCHITECTURE (implementation) — blocked exact attention
# =============================================================================
header("3. The idea behind FlashAttention — same answer, block by block")

print("size of the T x T score matrix (per head):")
for T in [1024, 8192]:
    print(f"    T = {T:>5}:  {T * T:>12,} scores = {T * T * 4 / 2**20:>5.0f} MiB as 32-bit floats")


def attention_full(q, k, v):
    """Standard attention: builds the whole score matrix at once."""
    scores = q @ k.T / math.sqrt(q.shape[-1])          # (Tq, Tk)  <- the big matrix
    return F.softmax(scores, dim=-1) @ v


def attention_blocked(q, k, v, block: int):
    """
    The same result without ever holding the full score matrix: visit the keys
    one block at a time and keep three small running quantities per query —
        m  the largest score seen so far      (for numerical safety)
        l  the running sum of e^(score - m)   (the softmax denominator)
        o  the running sum of e^(score - m) * value
    At the end, o / l is exactly softmax(scores) @ v.
    """
    Tq = q.shape[0]
    m = torch.full((Tq, 1), float("-inf"))
    l = torch.zeros(Tq, 1)
    o = torch.zeros(Tq, v.shape[-1])
    for start in range(0, k.shape[0], block):
        kb, vb = k[start:start + block], v[start:start + block]
        s = q @ kb.T / math.sqrt(q.shape[-1])          # (Tq, block) — a small tile only
        m_new = torch.maximum(m, s.max(dim=-1, keepdim=True).values)
        shrink = torch.exp(m - m_new)                  # rescale what we had to the new maximum
        e = torch.exp(s - m_new)
        l = l * shrink + e.sum(dim=-1, keepdim=True)
        o = o * shrink + e @ vb
        m = m_new
    return o / l


q_, k_, v_ = torch.randn(64, 16), torch.randn(64, 16), torch.randn(64, 16)
full = attention_full(q_, k_, v_)
blocked = attention_blocked(q_, k_, v_, block=8)
print(f"\n64 tokens, keys visited in blocks of 8:")
print(f"    largest difference between the two outputs: {float((full - blocked).abs().max()):.1e}")
print("    -> rounding noise only. It is the SAME computation, reordered — not an approximation.")
print("    (Real FlashAttention also tiles the queries, fuses the steps into one GPU kernel,")
print("     and recomputes blocks during the backward pass instead of storing them.)")


# =============================================================================
# 4. TRAINING — a preference loss (Direct Preference Optimization)
# =============================================================================
header("4. Preference optimization — the DPO loss on toy numbers")

# For one prompt we have a PREFERRED response and a REJECTED response.
# log-probabilities of each whole response (ILLUSTRATIVE numbers):
ref_pref, ref_rej = -12.0, -11.0      # under the frozen reference model
beta = 0.1                            # how strongly to stay close to the reference


def dpo_loss(pol_pref: float, pol_rej: float) -> float:
    """-log sigmoid( beta * [ (gain of the preferred) - (gain of the rejected) ] )"""
    margin = (pol_pref - ref_pref) - (pol_rej - ref_rej)
    return float(-F.logsigmoid(torch.tensor(beta * margin)))


print("  loss = -log σ( β · [ (log π(preferred) − log π_ref(preferred)) − (log π(rejected) − log π_ref(rejected)) ] )")
print(f"  reference model: log p(preferred) = {ref_pref}, log p(rejected) = {ref_rej},  β = {beta}")
for pol_pref, pol_rej, note in [(-12.0, -11.0, "model = reference (start of training)"),
                                (-10.0, -13.0, "preferred up by 2, rejected down by 2"),
                                (-6.0, -17.0, "preferred up by 6, rejected down by 6")]:
    print(f"    log π(preferred) = {pol_pref:>6}, log π(rejected) = {pol_rej:>6}  ->  loss = {dpo_loss(pol_pref, pol_rej):.3f}   ({note})")
print(f"  (at the start the margin is 0, so the loss is -log 0.5 = ln 2 = {math.log(2):.3f})")


# =============================================================================
# 5. TRAINING — LoRA: low-rank adaptation
# =============================================================================
header("5. LoRA — freeze W, learn a low-rank update B·A")


class LoRALinear(nn.Module):
    """
    A linear layer  y = W x  whose big matrix W is FROZEN.
    Two small matrices are trained instead:
        A : r x d_in     (starts random)
        B : d_out x r    (starts at zero, so at first B·A = 0 and nothing changes)
    Effective weight:  W' = W + B·A
    """

    def __init__(self, d_in: int, d_out: int, r: int):
        super().__init__()
        self.W = nn.Parameter(torch.randn(d_out, d_in) * 0.02, requires_grad=False)  # frozen
        self.A = nn.Parameter(torch.randn(r, d_in) * 0.02)                           # trainable
        self.B = nn.Parameter(torch.zeros(d_out, r))                                 # trainable

    def forward(self, x):  # x: (batch, d_in)
        # W x  +  B (A x)   — the full matrix B·A is never built during training
        return x @ self.W.T + (x @ self.A.T) @ self.B.T

    def merged_weight(self):
        return self.W + self.B @ self.A


d, r = 768, 8
layer = LoRALinear(d, d, r)
frozen = layer.W.numel()
trainable = layer.A.numel() + layer.B.numel()
print(f"  W: {d} x {d} = {frozen:,} numbers  (frozen)")
print(f"  A: {r} x {d} = {layer.A.numel():,}    B: {d} x {r} = {layer.B.numel():,}")
print(f"  trainable: 2 x {r} x {d} = {trainable:,}  =  {trainable / frozen:.1%} of the size of W")

# A toy fine-tuning task: the "new behaviour" is W plus a hidden low-rank change.
true_delta = (torch.randn(d, 4) @ torch.randn(4, d)) * 0.02
W_target = layer.W + true_delta
W_before, A_before, B_before = layer.W.clone(), layer.A.detach().clone(), layer.B.detach().clone()

opt = torch.optim.Adam([p for p in layer.parameters() if p.requires_grad], lr=0.01)
print("\n  training only A and B (Adam, learning rate 0.01, batch of 64 random inputs):")
for step in range(301):
    x = torch.randn(64, d)
    loss = F.mse_loss(layer(x), x @ W_target.T)
    if step in (0, 1, 2, 3, 50, 100, 300):
        print(f"    step {step:>3}   loss = {loss.item():.4f}")
    opt.zero_grad()
    loss.backward()
    opt.step()

print(f"\n  largest change in any entry of W: {float((layer.W - W_before).abs().max()):.1f}   (frozen: it never moved)")
print(f"  largest change in any entry of A: {float((layer.A.detach() - A_before).abs().max()):.3f}")
print(f"  largest change in any entry of B: {float((layer.B.detach() - B_before).abs().max()):.3f}")

x = torch.randn(4, d)
with torch.no_grad():
    diff = (layer(x) - x @ layer.merged_weight().T).abs().max()
print(f"  after training, merge once: W' = W + B·A  (output differs by {float(diff):.0e}: rounding only)")
print(f"  adapter file: {trainable:,} numbers instead of {frozen:,}")

n_adapted = N_LAYERS * 2  # e.g. the query and value projections of every layer
total_lora = n_adapted * trainable
print(f"\n  on GPT-2 small: rank-{r} adapters on 2 attention matrices in each of {N_LAYERS} layers")
print(f"    = {n_adapted} x {trainable:,} = {total_lora:,} trainable numbers "
      f"= {total_lora / GPT2_SMALL_PARAMS:.2%} of the model's {GPT2_SMALL_PARAMS:,}")


# =============================================================================
# 6. DEPLOYMENT — quantization
# =============================================================================
header("6. Quantization — fewer bits per weight")


def quantize(w: torch.Tensor, bits: int):
    """
    Symmetric 'absmax' quantization, the simplest scheme:
        scale = (largest |weight|) / (largest integer the bits can hold)
        q     = round(w / scale)          <- small integers, this is what is stored
        w_hat = q * scale                 <- de-quantized, this is what is used
    """
    q_max = 2 ** (bits - 1) - 1           # 127 for 8 bits, 7 for 4 bits
    scale = float(w.abs().max()) / q_max
    q = torch.round(w / scale).clamp(-q_max, q_max)
    return q, scale, q * scale


W_small = torch.tensor([[0.418, -1.270, 0.083],
                        [0.912, -0.337, 0.654],
                        [-0.706, 0.251, 1.134]], dtype=torch.float64)  # ILLUSTRATIVE weights
print("a small weight matrix (ILLUSTRATIVE):")
for row in W_small:
    print("    " + fl(row, 3))
for bits in (8, 4):
    q, scale, w_hat = quantize(W_small, bits)
    err = (W_small - w_hat).abs()
    print(f"\n  {bits}-bit: integers from {-(2 ** (bits - 1) - 1)} to {2 ** (bits - 1) - 1},  scale = 1.270 / {2 ** (bits - 1) - 1} = {scale:.5f}")
    print("    stored integers q = round(w / scale):")
    for row in q:
        print("        [" + ", ".join(f"{int(v):>5}" for v in row) + "]")
    print("    de-quantized  q x scale:")
    for row in w_hat:
        print("        " + fl(row, 3))
    print(f"    rounding error: largest {float(err.max()):.3f}, mean {float(err.mean()):.4f}   (never more than scale / 2 = {scale / 2:.4f})")

print(f"\na {D_MODEL} x {D_MODEL} matrix of random weights (standard deviation 0.02), and a random input x:")
W_big = torch.randn(D_MODEL, D_MODEL) * 0.02
x_big = torch.randn(D_MODEL)
n_w = W_big.numel()
print(f"    32-bit floats: {n_w * 4:>9,} bytes")
for bits in (8, 4):
    q, scale, w_hat = quantize(W_big, bits)
    rel_w = float((W_big - w_hat).abs().mean() / W_big.abs().mean())
    rel_y = float((W_big @ x_big - w_hat @ x_big).norm() / (W_big @ x_big).norm())
    print(f"    {bits}-bit integers: {n_w * bits // 8:>8,} bytes ({32 // bits}x smaller)   "
          f"mean weight error {rel_w:.1%} of the mean |weight|   error in W·x {rel_y:.1%}")
print("    (plain rounding like this is the crudest method; practical low-bit schemes use")
print("     finer-grained scales and calibration to lose much less)")


# =============================================================================
# 7. DEPLOYMENT — distillation
# =============================================================================
header("7. Distillation — a student learns the teacher's soft targets")

candidates = [" mat", " floor", " sofa", " roof", " moon"]
teacher_logits = torch.tensor([3.2, 2.1, 1.4, 0.3, -1.0])   # the course's ILLUSTRATIVE next-token logits
student_logits = torch.tensor([1.0, 1.5, 0.2, 0.9, 0.4])    # an untrained student (ILLUSTRATIVE)

print("  candidates:            " + str(candidates))
for temp in (1.0, 2.0):
    print(f"  teacher, temperature {temp:g}: {fl(F.softmax(teacher_logits / temp, dim=-1))}")
print(f"  student, temperature 2: {fl(F.softmax(student_logits / 2.0, dim=-1))}")
print("  a one-hot 'hard' target: [1, 0, 0, 0, 0]  — says nothing about floor vs. moon")


def soft_cross_entropy(student, teacher, temp: float):
    """
    Cross-entropy with the teacher's SOFT distribution as the target:
        L = - sum_i  p_i * ln(s_i)
    p = softmax(teacher logits / temp),  s = softmax(student logits / temp).
    With a one-hot target this is the familiar -ln p(correct) from Episode 5.
    (Hinton et al. 2015 also multiply by temp^2 to keep gradient sizes comparable
     when this is mixed with the ordinary hard-label loss; left out here.)
    """
    p_teacher = F.softmax(teacher / temp, dim=-1)
    log_s = F.log_softmax(student / temp, dim=-1)
    return -(p_teacher * log_s).sum()


TEMP = 2.0
p_soft = F.softmax(teacher_logits / TEMP, dim=-1)
floor_loss = float(-(p_soft * p_soft.log()).sum())  # the lowest possible value: student == teacher
print(f"\n  soft cross-entropy at temperature {TEMP:g}:  L = -Σ p_i ln s_i")
terms = -(p_soft * F.log_softmax(student_logits / TEMP, dim=-1))
print(f"    the five terms -p_i ln s_i: {fl(terms)}  sum = {float(terms.sum()):.3f}")
s = student_logits.clone().requires_grad_(True)
opt = torch.optim.SGD([s], lr=0.5)
for step in range(201):
    loss = soft_cross_entropy(s, teacher_logits, TEMP)
    if step in (0, 10, 50, 200):
        print(f"    step {step:>3}  loss = {loss.item():.3f}   student at temperature 2: {fl(F.softmax(s.detach() / TEMP, dim=-1))}")
    opt.zero_grad()
    loss.backward()
    opt.step()
print(f"    teacher at temperature 2 (the soft targets):       {fl(p_soft)}")
print(f"    lowest possible loss (student = teacher): {floor_loss:.3f}")
print(f"    student at temperature 1 after training: {fl(F.softmax(s.detach(), dim=-1))}")
print(f"    teacher at temperature 1:                {fl(F.softmax(teacher_logits, dim=-1))}")


# =============================================================================
# 8. DEPLOYMENT — retrieval for RAG
# =============================================================================
header("8. Retrieval — cosine similarity chooses what goes into the prompt")

# In a real system an embedding model turns each text into a vector with
# hundreds of dimensions. Here: four hand-made dimensions, ILLUSTRATIVE,
# loosely meaning  [library, food, parking, opening times].
documents = [
    ("The library opens at 9 a.m. on weekdays.",        [0.9, 0.0, 0.0, 0.8]),
    ("The cafeteria serves lunch from 12 to 2.",        [0.0, 0.9, 0.0, 0.5]),
    ("Parking permits are renewed every January.",      [0.1, 0.0, 0.9, 0.2]),
    ("On Saturdays the library closes at 1 p.m.",       [0.8, 0.0, 0.1, 0.6]),
]
question = "When does the library open?"
q_vec = torch.tensor([0.8, 0.1, 0.0, 0.9])

doc_vecs = torch.tensor([v for _, v in documents])
# cosine similarity = dot product of the two vectors after scaling each to length 1
cos = (doc_vecs @ q_vec) / (doc_vecs.norm(dim=-1) * q_vec.norm())
print(f"  question: {question!r}   vector {fl(q_vec, 1)}")
for (text, vec), c in zip(documents, cos):
    print(f"    cosine {float(c):.3f}   {text}")

TOP = 2
best = cos.topk(TOP).indices.tolist()
print(f"\n  top {TOP} documents: {[i + 1 for i in best]}")
prompt = "Use the context to answer.\n" + "".join(f"Context: {documents[i][0]}\n" for i in best) + f"Question: {question}\nAnswer:"
print("  the prompt the frozen model actually receives:\n")
for line in prompt.split("\n"):
    print("      " + line)
print("\n  The model's weights did not change. Only its INPUT did.")
