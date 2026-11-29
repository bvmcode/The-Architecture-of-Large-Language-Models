# Episode 10: Multi-Head Attention and the Transformer Block

*Module 3 · From neural networks to transformers*

> Several heads, a mask that hides the future, and the stackable unit every large language model repeats

## Learning objectives

- Explain why a single attention pattern per token is limiting, and how multi-head attention removes the limit.
- Describe multi-head attention step by step: project each token into h small subspaces, attend in each independently, concatenate, and apply the output projection W_O.
- Show that h heads of size d_model / h cost the same number of weights as one head of size d_model (GPT-2 small: 12 × 64 = 768).
- Explain why an autoregressive language model must not attend to later tokens, during training and during generation.
- Apply a causal mask by hand: set the scores above the diagonal to −∞ before the softmax, and compute the resulting weights and outputs.
- Explain what a residual connection x + f(x) does for information and for gradients, and describe the residual stream.
- Compute layer normalization by hand: LN(x) = γ · (x − μ)/σ + β, naming every symbol.
- Assemble a pre-norm transformer block, x = x + Attention(LN(x)) then x = x + FFN(LN(x)), give the shape of every major tensor inside it, and count its parameters.

## Five key takeaways

1. Multi-head attention runs several attentions in parallel, each in its own subspace, then concatenates and projects.
2. The causal mask sets scores for later tokens to −∞, so no token can see the future.
3. A residual connection, x + f(x), gives information and gradients a clean path.
4. Layer normalization rescales each token's vector to mean 0 and standard deviation 1.
5. A block is x = x + Attention(LN(x)), then x = x + FFN(LN(x)); the shape is unchanged, so blocks stack.

## Review questions

1. **Why can twelve small heads capture more than one big head, and why do they cost about the same?**

   <details><summary>Answer</summary>

   One head gives each token a single row of attention weights that must sum to 1, so different relationships (reference, grammar, position …) compete inside one average. Twelve heads give twelve independent rows, each computed in its own 64-dimensional subspace, so each can follow a different relationship. The cost is the same because twelve query matrices of 64 × 768 hold exactly as many weights as one of 768 × 768 (12 × 49,152 = 589,824), and likewise for keys and values.

   </details>

2. **Why must an autoregressive language model not attend to later tokens — in training, and in generation?**

   <details><summary>Answer</summary>

   In training, the model must predict the next token at every position; if attention could look to the right, the answer would be visible and the model would learn to copy it instead of learning language. In generation, the later tokens have not been produced yet, so there is nothing to look at. Masking during training makes the two situations identical.

   </details>

3. **A token's masked scores are 1.414, 2.828 and −∞. What are its attention weights, and why do they still sum to one?**

   <details><summary>Answer</summary>

   e^1.414 ≈ 4.11, e^2.828 ≈ 16.92 and e^(−∞) = 0; the total is 21.03, so the weights are 0.196, 0.804 and exactly 0. They sum to one because the mask is applied before the softmax: softmax always divides by the total of the terms that remain, so the weight is shared among the tokens that are allowed.

   </details>

4. **What does a residual connection contribute to a deep stack, and what does layer normalization contribute?**

   <details><summary>Answer</summary>

   A residual connection passes the input on unchanged and adds the layer's output to it (x + f(x)). Each layer only has to compute a correction, and the gradient gets a direct path backward (the slope of x + f(x) is 1 + f′(x)), which counters vanishing gradients. Layer normalization rescales each token's vector to mean 0 and standard deviation 1 (then applies the learned γ and β), so every sublayer receives inputs in a stable range, however many layers came before.

   </details>

5. **In GPT-2 small, what are the shapes of a block's input, its attention scores, and its feed-forward hidden layer?**

   <details><summary>Answer</summary>

   Input: (B, T, 768). Attention scores: (B, 12, T, T) — for every sequence and every one of the 12 heads, one score per pair of tokens. Feed-forward hidden layer: (B, T, 3072), four times d_model. The block's output is (B, T, 768) again.

   </details>

## Exercises

1. By hand, apply layer normalization to the vector [2, 4, 4, 10], with γ = 1 and β = 0: find the mean, the standard deviation and the four normalized entries. Check your answer with layer_norm_by_hand in python_demos/ep10_transformer_block.py.
2. In python_demos/ep10_transformer_block.py, change N_HEADS from 12 to 6. Before you run it, predict the new shape of the attention scores, and the new parameter count of the block. (One of the two does not change. Why?)

## New terms in this episode

| Term | Meaning |
|---|---|
| **Attention head** | One complete scaled dot-product attention, with its own query, key and value matrices. A layer runs several heads side by side. |
| **Multi-head attention** | Several attention heads run in parallel on the same token vectors, each in its own lower-dimensional subspace; their outputs are concatenated and passed through an output projection. |
| **Representation subspace** | The smaller space a head works in: its matrices project each d_model-dimensional token vector down to d_model / h numbers (768 → 64 in GPT-2 small). |
| **Concatenation** | Placing vectors end to end to make one longer vector: twelve head outputs of 64 numbers become one vector of 768. |
| **Output projection (W_O)** | The learned linear map applied to the concatenated head outputs; it mixes the results of the heads into a single d_model-dimensional vector. |
| **Autoregressive model** | A model that generates a sequence one element at a time, each new element computed from the ones produced before it. |
| **Causal attention / causal mask** | Attention in which a token may attend only to itself and to earlier tokens. Enforced by a mask that sets the scores above the diagonal to −∞ before the softmax, so those weights become exactly 0. |
| **Residual connection (skip connection)** | Adding a layer's input to its output: y = x + f(x). The layer computes a correction, and information and gradients have a direct path past it. |
| **Residual stream** | The view of a token's vector as a running sum that passes straight through the model; every sublayer reads from it and adds its output back into it. |
| **Standard deviation (σ)** | A measure of spread: the square root of the average squared distance of the entries from their mean. (In this episode σ is this number, not the sigmoid function.) |
| **Layer normalization (LayerNorm, LN)** | LN(x) = γ · (x − μ)/σ + β, computed separately for each token's vector: subtract its mean μ, divide by its standard deviation σ, then scale and shift by the learned vectors γ and β. |
| **Feed-forward network (FFN, MLP)** | The second sublayer of a block: FFN(x) = W₂ · GELU(W₁x + b₁) + b₂, expanding to 4 × d_model and back, applied to every position independently. |
| **SwiGLU** | A gated feed-forward variant used in many recent models in place of the ReLU or GELU feed-forward layer (Shazeer, 2020). |
| **Transformer block** | The repeated unit of a transformer: multi-head attention and a feed-forward network, each wrapped in a normalization and a residual connection. |
| **Pre-norm / post-norm** | Where the normalization sits. Pre-norm: x + f(LN(x)) (GPT-2 and most modern models). Post-norm: LN(x + f(x)) (the original 2017 transformer). |
| **B, T** | Batch size (number of sequences processed together) and sequence length (number of tokens). Activations in a transformer have shape (B, T, d_model). |

## References

- Vaswani et al. (2017), "Attention Is All You Need", NeurIPS 2017, arXiv:1706.03762 — multi-head attention (section 3.2.2), masking in the decoder, the position-wise feed-forward network with ReLU (section 3.3), residual connections with post-norm.
- Radford et al. (2019), "Language Models are Unsupervised Multitask Learners" (GPT-2) — layer normalization moved to the input of each sub-block (pre-norm); GPT-2 small: 12 layers, d_model 768, 12 heads; the larger GPT-2 models have 24, 36 and 48 layers.
- He, Zhang, Ren & Sun (2016), "Deep Residual Learning for Image Recognition", CVPR 2016, arXiv:1512.03385 — residual connections.
- Ba, Kiros & Hinton (2016), "Layer Normalization", arXiv:1607.06450.
- Hendrycks & Gimpel (2016), "Gaussian Error Linear Units (GELUs)", arXiv:1606.08415.
- Shazeer (2020), "GLU Variants Improve Transformer", arXiv:2002.05202 — SwiGLU.
- Xiong et al. (2020), "On Layer Normalization in the Transformer Architecture", ICML 2020, arXiv:2002.04745 — pre-norm versus post-norm.
- Elhage et al. (2021), "A Mathematical Framework for Transformer Circuits", https://transformer-circuits.pub/2021/framework/index.html — the residual-stream view.
- Clark, Khandelwal, Levy & Manning (2019), "What Does BERT Look at? An Analysis of BERT's Attention", arXiv:1906.04341 — heads in a trained model that attend to neighbouring positions, to syntactic relations and to coreferent mentions. (The head patterns drawn in this episode are illustrative, not taken from a model.)
- Brown et al. (2020), "Language Models are Few-Shot Learners" (GPT-3), arXiv:2005.14165 — 96 layers in the largest model.
- PyTorch documentation — torch.nn.LayerNorm, torch.nn.Linear, torch.nn.functional.gelu, torch.nn.functional.scaled_dot_product_attention (is_causal), Tensor.masked_fill — https://pytorch.org/docs/stable/

Full citations: [`references/bibliography.md`](../../references/bibliography.md)

## Code for this episode

- [`code/ep10_transformer_block.py`](code/ep10_transformer_block.py)

## Next episode

**Inside a Modern Decoder-Only Transformer** — From token IDs to next-token probabilities: embeddings, a stack of blocks, and a projection onto the vocabulary.
