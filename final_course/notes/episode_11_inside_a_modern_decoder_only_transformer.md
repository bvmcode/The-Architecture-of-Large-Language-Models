# Episode 11: Inside a Modern Decoder-Only Transformer

*Module 3 · From neural networks to transformers*

> From token IDs to next-token probabilities — and what today's models change

## Learning objectives

- Explain how encoder–decoder, decoder-only and encoder-only transformers differ, and why GPT-style models are decoder-only.
- Trace the complete data path from token IDs to next-token probabilities, giving the shape of the data at every stage: (T) → (T, 768) → … → (T, 50,257).
- Explain the vocabulary projection (language-modelling head): logits = h Wᵀ, one dot product per vocabulary token, followed by softmax.
- Explain why every position produces a prediction for its own next token, which row is read when generating, and what weight tying is.
- Compare learned absolute, sinusoidal and rotary position methods, and explain why relative position is what attention usually needs.
- Explain RoPE mathematically: rotating each pair of query and key coordinates by position × θ_i makes the score depend only on the difference of the two positions.
- Distinguish the foundational transformer design from implementation choices (normalization placement and type, activation, position method, attention variants, bias terms, weight tying, sizes), and compare GPT-2 with a LLaMA-style model.
- Count the parameters of GPT-2 small component by component — 124,439,808 — and say where most of them are.

## Five key takeaways

1. A decoder-only transformer is one stack of blocks with causal self-attention; GPT-style models are built this way.
2. The data path: token IDs, embeddings plus positions, N blocks, a final norm, a projection to vocabulary logits, softmax.
3. Every position predicts its own next token; to generate, we read the last row.
4. RoPE rotates queries and keys by position, so attention scores depend on relative distance.
5. The skeleton is shared; norms, activations, position methods and sizes vary between model families.

## Review questions

1. **What did GPT-style models keep from the 2017 transformer, and what did they drop?**

   <details><summary>Answer</summary>

   They kept the decoder-style stack: blocks of causal (masked) self-attention and feed-forward layers, generating one token at a time. They dropped the encoder, and with it the cross-attention sublayer through which the decoder looked at the encoder's output. The prompt and the continuation are one sequence processed by one stack.

   </details>

2. **For a sequence of T tokens, what is the shape of the logits, and which row is used to generate the next token?**

   <details><summary>Answer</summary>

   T × vocabulary size (5 × 50,257 for the course sentence in GPT-2; with a batch dimension, B × T × 50,257). Every row is a prediction for the token after that position; to generate, we apply softmax to the last row and choose the next token from it.

   </details>

3. **What is weight tying, and how many parameters does it save in GPT-2 small?**

   <details><summary>Answer</summary>

   The output projection (language-modelling head) uses the token embedding matrix E itself instead of a separate matrix, so a token's logit is the dot product of the final vector with that token's embedding. In GPT-2 small it saves 50,257 × 768 = 38,597,376 parameters (163,037,184 untied vs 124,439,808 tied).

   </details>

4. **Why does a RoPE attention score depend only on the distance between two tokens?**

   <details><summary>Answer</summary>

   The query at position m is rotated by mθ and the key at position n by nθ. A dot product does not change when both vectors are rotated by the same angle, so we may turn both back by mθ: the query returns to q and the key is left rotated by (n − m)θ. Hence (R(mθ)q) · (R(nθ)k) = q · R((n − m)θ)k: the positions enter only through n − m.

   </details>

5. **Name three things that differ between GPT-2 and a LLaMA-style model, and three that are the same.**

   <details><summary>Answer</summary>

   Different (any three): LayerNorm vs RMSNorm; GELU vs SwiGLU feed-forward; learned absolute position table added to the embeddings vs RoPE applied to queries and keys inside attention; bias terms vs none; tied vs separate output weights; sizes. The same: token embeddings, a decoder-only stack of pre-norm blocks with causal self-attention, feed-forward layers and residual connections, a final norm, a projection to vocabulary logits and softmax.

   </details>

## Exercises

1. By hand: take q = (2, 1), k = (1, 2) and θ = 30°. A key three positions behind the query is turned by −90° relative to it. Rotate k by −90°, then compute q · k. The demo, python_demos/ep11_decoder_only_model.py, prints 3.000 — do you get the same?
2. Predict first, then check with the demo: how many parameters would GPT-2 small have without weight tying? And with 24 blocks instead of 12? Then set tie=False and n_layer=24 in gpt2_small() to confirm.

## New terms in this episode

| Term | Meaning |
|---|---|
| **Encoder–decoder transformer** | The original 2017 design for translation: an encoder with unmasked self-attention reads the input, and a decoder with causal self-attention writes the output while attending to the encoder through cross-attention. |
| **Cross-attention** | Attention whose queries come from one sequence (the decoder's) and whose keys and values come from another (the encoder's output). Decoder-only models do not have it. |
| **Decoder-only transformer** | A single stack of blocks with causal self-attention that reads a sequence left to right and predicts the next token; the architecture of GPT-style generative models. |
| **Encoder-only transformer** | A stack with unmasked (bidirectional) self-attention, such as BERT; suited to understanding and classifying text rather than generating it. |
| **N (number of layers)** | The number of transformer blocks stacked in a model; 12 in GPT-2 small. |
| **Output normalization (final layer norm)** | One last normalization applied to every position's vector after the last block, before the vocabulary projection. |
| **Vocabulary projection (language-modelling head, unembedding)** | The final linear map from d_model to vocabulary size: logits = h Wᵀ, where W has one row per vocabulary token. Each logit is the dot product of a position's final vector with one row of W. |
| **Weight tying** | Using the token embedding matrix E also as the output matrix W, so the model learns one vocabulary × d_model matrix instead of two. GPT-2 does this. |
| **Absolute position encoding** | A position method that gives each position number its own vector (learned, as in GPT-2, or sinusoidal, as in the 2017 transformer), added to the token embeddings at the input. |
| **Relative position** | How far apart two tokens are (the difference of their positions), as opposed to where each one is. |
| **Rotary position embedding (RoPE)** | A position method that rotates each pair of coordinates of every query and key vector by an angle proportional to the token's position, inside attention. The query–key score then depends only on the distance between the two tokens. It has no learnable parameters. |
| **Rotation matrix R(α)** | The 2 × 2 matrix [[cos α, −sin α], [sin α, cos α]]; multiplying a 2-D vector by it turns the vector by the angle α without changing its length. |
| **θ_i (RoPE frequency)** | The rotation step, in radians per position, of coordinate pair i: θ_i = 10000^(−2i/d), for i = 0 … d/2 − 1. |
| **RMSNorm** | A normalization that divides a vector by its root mean square, √(mean of x²), and multiplies by a learned scale; unlike layer norm it does not subtract the mean and has no shift. |
| **SwiGLU** | A gated feed-forward layer: one linear branch, passed through the SiLU (Swish) activation, multiplies a second linear branch before the output projection. Used in LLaMA-style models. |
| **Pre-norm / post-norm** | Whether normalization is applied before each sublayer, inside the residual branch (pre-norm: GPT-2 and most later models), or after the residual addition (post-norm: the 2017 transformer). |

## References

- Vaswani et al. (2017), "Attention Is All You Need", NeurIPS 2017, arXiv:1706.03762 — the encoder–decoder transformer; sinusoidal positions; post-norm.
- Radford et al. (2018), "Improving Language Understanding by Generative Pre-Training", OpenAI — GPT-1, decoder-only pre-training.
- Radford et al. (2019), "Language Models are Unsupervised Multitask Learners", OpenAI — GPT-2: pre-norm, learned positions, 50,257-token vocabulary, 12 layers × 768 (124M parameters) for the small model.
- Devlin, Chang, Lee & Toutanova (2019), "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", NAACL 2019, arXiv:1810.04805 — an encoder-only model.
- Press & Wolf (2017), "Using the Output Embedding to Improve Language Models", EACL 2017, arXiv:1608.05859 — weight tying.
- Su et al. (2021), "RoFormer: Enhanced Transformer with Rotary Position Embedding", arXiv:2104.09864 — RoPE.
- Zhang & Sennrich (2019), "Root Mean Square Layer Normalization", NeurIPS 2019, arXiv:1910.07467 — RMSNorm.
- Shazeer (2020), "GLU Variants Improve Transformer", arXiv:2002.05202 — SwiGLU.
- Touvron et al. (2023), "LLaMA: Open and Efficient Foundation Language Models", arXiv:2302.13971 — pre-norm with RMSNorm, SwiGLU, RoPE; Table 2: the 6.7B model has 32 layers, dimension 4,096 and 32 heads. (No bias terms and a separate output matrix: as in the released reference implementation.)
- Ainslie et al. (2023), "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints", EMNLP 2023, arXiv:2305.13245 — grouped-query attention (covered in Episode 14).
- The parameter count 124,439,808 is computed by python_demos/ep11_decoder_only_model.py and matches Hugging Face's GPT2LMHeadModel with the default GPT2Config. The next-token probabilities and the 2-D RoPE example (θ = 30°) are illustrative.

Full citations: [`references/bibliography.md`](../../references/bibliography.md)

## Code for this episode

- [`code/ep11_decoder_only_model.py`](code/ep11_decoder_only_model.py)

## Next episode

**How an LLM Is Actually Trained** — Shifted targets, a loss at every position, backpropagation through the whole stack and the AdamW update: one complete training step.
