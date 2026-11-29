# Tiny GPT — a complete GPT-style language model you can read in one sitting

Code for **Episode 15, "Build a Tiny GPT From Scratch"**, of *The Architecture of
Large Language Models*.

A character-level, decoder-only transformer in plain PyTorch. Nothing is imported
ready-made: there is no pretrained model, and the model does not use
`nn.Transformer`, `nn.MultiheadAttention` or `F.scaled_dot_product_attention`
(those appear only in `checks.py`, as a referee for our own implementation).
It trains in about a minute and a half on an Apple-silicon laptop (MPS), and in a
few minutes on an ordinary CPU.

## Files

| file | what it is |
|---|---|
| `model.py` | the whole model: tokenizer, embeddings, layer norm, multi-head causal self-attention, feed-forward, block, output projection, loss, generation — plus `trace_forward()` (tensor shapes through the forward pass) and `count_parameters()` |
| `train.py` | data loading, batches (targets = inputs shifted by one), the training loop with AdamW, loss log, samples, checkpoint |
| `generate.py` | load the checkpoint and write text (temperature and top-k sampling) |
| `checks.py` | hand-computed gradients vs autograd, and our layers vs PyTorch's reference implementations |
| `export_for_episode.py` | gathers the real results into `episodes/episode_15/scenes/data.json` for the animation |
| `build_notebook.py` | builds and executes `notebooks/ep15_tiny_gpt.ipynb` |
| `data/input.txt` | the training text |
| `results/` | output of the run shown in the episode |

## Where each idea of the course lives

| idea | taught in | code |
|---|---|---|
| tokenization (vocabulary, encode, decode) | Ep 8 | `CharTokenizer` |
| token embeddings | Ep 8 | `TinyGPT.token_emb` |
| positional information (learned position embeddings) | Ep 8, 11 | `TinyGPT.pos_emb` |
| self-attention `softmax(QKᵀ/√d_k) V` | Ep 9 | `CausalSelfAttention.forward` |
| causal masking | Ep 10 | `self.mask`, `masked_fill(..., -inf)` |
| multi-head attention | Ep 10 | `split_heads`, `W_O` |
| feed-forward layers (GELU) | Ep 10 | `FeedForward` |
| residual connections | Ep 10 | `Block.forward` (`x = x + ...`) |
| layer normalization | Ep 10 | `LayerNorm` |
| the decoder-only model, output projection | Ep 11 | `TinyGPT.forward`, `TinyGPT.head` |
| loss: cross-entropy on shifted targets | Ep 5, 12 | `F.cross_entropy` in `TinyGPT.forward`, `get_batch` in `train.py` |
| forward propagation | Ep 4 | `logits, loss = model(xb, yb)` |
| backpropagation | Ep 6 | `loss.backward()` (verified by hand in `checks.py`) |
| optimizer steps (AdamW), learning-rate schedule | Ep 7, 12 | `optimizer.step()`, `lr_at` |
| text generation: temperature, top-k | Ep 13 | `TinyGPT.generate` |

## Run it

From the project root, with the project's virtualenv:

```bash
.venv/bin/python python_demos/tiny_gpt/model.py        # tensor shapes + parameter count
.venv/bin/python python_demos/tiny_gpt/train.py        # train (5,000 steps) -> results/
.venv/bin/python python_demos/tiny_gpt/checks.py       # gradient and reference checks
.venv/bin/python python_demos/tiny_gpt/generate.py --prompt "ROMEO:" --tokens 400
.venv/bin/python python_demos/tiny_gpt/generate.py --compare      # temperatures / top-k side by side
```

`train.py --steps 300 --out /tmp/quick` gives a half-minute test run; `--device cpu`
forces the CPU.

## The model

| | |
|---|---|
| vocabulary | 65 characters |
| context | 128 characters |
| `d_model` | 128 |
| heads | 4 (32 dimensions each) |
| blocks | 4, pre-norm: `x = x + Attention(Norm(x))`, `x = x + FeedForward(Norm(x))` |
| feed-forward width | 512 |
| parameters | **824,832** — token embeddings 8,320 · position embeddings 16,384 · attention 262,656 · feed-forward 526,848 · layer norms 2,304 · output projection 8,320 |

Two deliberate simplifications: the query/key/value maps have no bias, and the
output projection is a separate matrix (GPT-2 ties it to the token-embedding
matrix; see Episode 11). There is no dropout and no KV cache.

## The run shown in the episode (`results/`)

Apple MPS, PyTorch 2.15, seed 1337, batch 64 × 128 characters, 5,000 AdamW steps
(warm-up 100 steps to 1e-3, cosine decay to 1e-4, weight decay 0.1):

| | |
|---|---|
| loss of a uniform guess, `ln 65` | 4.1744 |
| loss before training (train / validation) | 4.2090 / 4.2080 |
| loss after 5,000 steps (train / validation) | 1.1251 / 1.5406 |
| best validation loss | 1.5174 at step 3,700 |
| time spent in training steps | 85.1 s |

* `results/train_log.txt` — step, training loss, validation loss (every 100 steps, each averaged over 40 batches)
* `results/samples.txt` — text generated at steps 0, 100, 300, 1,000, 2,500 and 5,000
* `results/summary.json` — all of the above plus the parameter count by component
* `results/checks.txt`, `results/checks.json` — output of `checks.py`
* `results/generation_demo.txt` — one prompt at several temperatures and with top-k
* `results/checkpoint.pt` — the trained weights

The validation loss stops improving after about step 2,500 while the training
loss keeps falling: with under a megabyte of training text, a model of this size
starts to memorise (overfitting, Episode 7). Exact numbers can differ in the last
digits on other hardware or PyTorch versions; on this machine the run reproduces
exactly.

## Training text

`data/input.txt` is the "tiny Shakespeare" file — about 1.1 MB (1,115,394
characters) of Shakespeare's plays, which are in the public domain — as
distributed with Andrej Karpathy's char-rnn project. Downloaded once from

    https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt

SHA-256: `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`

## What this model is not

It reads characters, not subword tokens; it has seen one megabyte of text, not
trillions of tokens; it has under a million parameters, not billions; it can look
back 128 characters; it has had no fine-tuning of any kind. It learns the *form*
of the text — spelling, line lengths, speaker names — and very little meaning.
The architecture and the training loop, however, are the same in kind as those of
a production LLM. The episode's last section goes through the differences.
