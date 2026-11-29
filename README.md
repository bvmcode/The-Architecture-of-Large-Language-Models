# The Architecture of Large Language Models

### Video course created with Claude Code with Fable 5.2

### Follow along with the [YouTube playlist](https://www.youtube.com/playlist?list=PLNUPhIayvx0c).

This course was selfishly created for me to better understand LLMs under the hood from the transformer architecture down to the neural net and the mathematics. I found it useful and wanted to share with everyone else.


## The Code

Runnable Python demos and Jupyter notebooks for the video course
**The Architecture of Large Language Models**: 16 episodes that go from
"what is a neural network?" to the mathematics inside modern LLMs, and end with
a small GPT built from scratch.

Every number shown on screen in the course is printed by the code here. Each
episode's script reproduces its worked examples, so you can check them,
change the inputs and see what happens. Most demos work everything out by hand
first, then check the result against PyTorch's own implementation.

```
python_demos/                one script per episode, plus the tiny GPT (Episode 15)
notebooks/                   step-by-step companion notebooks for seven episodes
final_course/transcripts/    timestamped narration transcript of every episode
```

## Setup

You need Python 3.10 or newer. The code was tested with Python 3.12 and
PyTorch 2.15 on macOS (Apple silicon).

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch numpy matplotlib tiktoken jupyterlab
```

Two packages are optional:

- `tiktoken` provides the real GPT-2 tokenizer used in Episodes 1, 8, 11 and 16.
It downloads the GPT-2 vocabulary the first time it is used, so it needs an
internet connection once. Without it, the scripts that use it skip that
section and say so.
- `transformers` (`pip install transformers`) is used only by Episode 11, to
check its hand-built GPT-2 against the Hugging Face implementation. It is
skipped if not installed.

No GPU is needed. The tiny GPT uses Apple MPS or CUDA if either is available,
and otherwise runs on the CPU.

## Running the demos

Run every command from the repository root:

```bash
python python_demos/course_examples.py
python python_demos/ep06_backprop_manual_vs_autograd.py
```

Each script prints its results section by section, in the order the episode
presents them. Most finish in a few seconds. The ones that train a model take
longer (see the table).

| Episode | Script | What it shows |
|---|---|---|
| — | `course_examples.py` | The course's shared running examples and their exact numbers: TinyNet (the 2-2-1 network of Episodes 4, 6 and 7), the "The cat sat on the ___" next-token example, the tiny 3-token attention example, and real GPT-2 token ids |
| 1 | `ep01_next_token_loop.py` | The generation loop in miniature: a word-counting (bigram) "model" predicts a next word, appends it, and repeats |
| 2 | `ep02_math_foundations.py` | Vectors, dot products, matrix multiplication, the transpose, exponentials and logarithms, derivatives, the chain rule, probability and gradient descent |
| 3 | `ep03_single_neuron.py` | One neuron by hand (z = w · x + b, then the sigmoid), turning its dials, a layer built from neurons, and counting parameters |
| 4 | `ep04_forward_propagation.py` | A forward pass through TinyNet three ways (plain Python, tensors with z = Wx + b, `nn.Linear`), with every shape printed, then batches |
| 5 | `ep05_activations_and_losses.py` | Why layers collapse without an activation; linear, sigmoid, tanh, ReLU and GELU; softmax; mean squared error and cross-entropy |
| 6 | `ep06_backprop_manual_vs_autograd.py` | Gradients three ways (nudging a weight, the chain rule by hand, `loss.backward()`) and a check that they agree, then one update step |
| 7 | `ep07_training_loop.py` | Training TinyNet for 20 steps; learning rates; batch, mini-batch and stochastic descent; overfitting and regularization; initialization; momentum, Adam and AdamW |
| 8 | `ep08_tokenization_and_embeddings.py` | Byte Pair Encoding from scratch, real GPT-2 tokenizations, the embedding matrix, cosine similarity, and positional encodings |
| 9 | `ep09_attention.py` | Scaled dot-product attention, one operation at a time; why we divide by √d_k; self-attention with learned Q, K, V; a check against PyTorch |
| 10 | `ep10_transformer_block.py` | The causal mask, multi-head attention written out, residual connections, layer norm by hand, the feed-forward network, and a full transformer block at GPT-2 sizes |
| 11 | `ep11_decoder_only_model.py` | A GPT-2-shaped model from scratch, its forward pass with shapes, all 124,439,808 parameters counted, RoPE, RMSNorm and SwiGLU |
| 12 | `ep12_training_step.py` | A complete small pretraining pipeline: data cleaning, shifted targets, one training step, warm-up and decay, gradient accumulation, a real training run, and checkpoints (about 2 minutes) |
| 13 | `ep13_sampling_and_kv_cache.py` | Greedy decoding, temperature, top-k, top-p and repetition penalty; the generation loop; chat templates; the context window; the KV cache with and without caching |
| 14 | `ep14_lora_and_quantization.py` | Toy versions of scaling laws, mixture of experts, grouped-query attention, blocked (FlashAttention-style) attention, DPO, LoRA, quantization, distillation and retrieval |
| 15 | `tiny_gpt/` | The capstone: a complete character-level GPT (see below) |
| 16 | `ep16_two_flows.py` | One small transformer used both ways: the inference flow (parameters read) and the training flow (parameters written) through the same forward function |

Some examples are illustrative rather than taken from a trained model. Examples
are the next-token probabilities for "The cat sat on the" and the
hand-made embedding tables. The scripts label every such case where it appears.

## The tiny GPT (Episode 15)

`python_demos/tiny_gpt/` is a complete GPT-style language model in plain
PyTorch, with no ready-made transformer layers and no pretrained weights. It has
824,832 parameters and trains on about 1 MB of Shakespeare. The training text
and a trained checkpoint are included.

```bash
python python_demos/tiny_gpt/model.py                       # tensor shapes and parameter count
python python_demos/tiny_gpt/train.py                       # train for 5,000 steps (about 1.5 min on Apple silicon, longer on a CPU)
python python_demos/tiny_gpt/train.py --steps 300 --out /tmp/quick   # quick test run
python python_demos/tiny_gpt/checks.py                      # hand-computed gradients vs. autograd, our layers vs. PyTorch's
python python_demos/tiny_gpt/generate.py --prompt "ROMEO:" --tokens 400
python python_demos/tiny_gpt/generate.py --temperature 0.5 --top_k 10
```

Running `train.py` without `--out` overwrites the included results and
checkpoint in `tiny_gpt/results/`. [`tiny_gpt/README.md`](python_demos/tiny_gpt/README.md)
maps every idea of the course to the line of code that implements it, and gives
the model's configuration and the results of the run shown in the episode.

Two files in that folder were used to make the video, not for learning.
`build_notebook.py` regenerates `notebooks/ep15_tiny_gpt.ipynb`.
`export_for_episode.py` writes data for the episode's animation, which is not
part of this repository, so it will not run here.

## Notebooks

The notebooks walk through the same material as the scripts in smaller steps,
with explanations between the cells. They are saved with their outputs, so you
can read them on GitHub without running anything.

```bash
jupyter lab notebooks/
```

| Notebook | Episode |
|---|---|
| `ep02_math_foundations.ipynb` | 2 · The mathematics you need |
| `ep04_forward_propagation.ipynb` | 4 · Forward propagation |
| `ep06_backpropagation.ipynb` | 6 · Backpropagation |
| `ep07_training.ipynb` | 7 · Gradient descent and training |
| `ep08_tokenization_and_embeddings.ipynb` | 8 · Tokenization and embeddings |
| `ep09_attention.ipynb` | 9 · Attention |
| `ep15_tiny_gpt.ipynb` | 15 · Build a tiny GPT from scratch |

`ep07_training.ipynb` and `ep15_tiny_gpt.ipynb` import code from
`python_demos/`, so keep the two folders side by side.

## Transcripts

`final_course/transcripts/` holds the full narration of each episode with
timestamps. You can search them for a topic, or read along while working
through the code.

## Notation

The code uses the same names as the videos:

| Symbol | Meaning |
|---|---|
| `x`, `ŷ`, `y` | input, prediction, target |
| `W`, `b` | weights, bias |
| `z`, `a` | weighted sum, activation (`a = f(z)`) |
| `L`, `η` (`lr`) | loss, learning rate |
| `Q`, `K`, `V`, `d_k` | queries, keys, values, key/query width |
| `B`, `T`, `d_model` | batch size, sequence length, vector width; tensors are shaped `(B, T, d_model)` |

## Reproducibility

Scripts fix their random seeds, and the course examples use 64-bit floats so
the printed values match the videos. Results that depend on random
initialization or on the hardware (mainly the training runs) can differ in the
last digits on another machine or PyTorch version.

## Third-party material

- `python_demos/tiny_gpt/data/input.txt` is the "tiny Shakespeare" text
(Shakespeare's plays, public domain), as distributed with Andrej Karpathy's
[char-rnn](https://github.com/karpathy/char-rnn) project.
- GPT-2 token ids come from OpenAI's GPT-2 vocabulary through the
[`tiktoken`](https://github.com/openai/tiktoken) library.
