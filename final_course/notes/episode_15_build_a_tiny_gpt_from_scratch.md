# Episode 15: Build a Tiny GPT From Scratch

*Module 5 · Building it and putting it together*

> Every part of the course as real code: written, trained on a laptop, and watched as it learns to write

## Learning objectives

- Write a character-level tokenizer: build the vocabulary, encode text to token IDs and decode IDs back to text.
- Read a complete GPT-style model in PyTorch and say which lines implement token embeddings, position embeddings, multi-head causal self-attention, the feed-forward network, residual connections, layer normalization and the output projection.
- Follow the shape of the tensor through the whole forward pass, from (B, T) token IDs to (B, T, vocabulary) logits, and count the parameters component by component.
- Explain how inputs and shifted targets give a cross-entropy loss at every position, and why an untrained model's loss is about ln(vocabulary size).
- Write the five-line training step (batch, forward, zero_grad, backward, AdamW step) and relate loss.backward() to the chain rule: the gradient at the logits is (softmax − one-hot) / N.
- Read a real training curve (training and validation loss, perplexity, overfitting) and watch generated text improve from noise to Shakespeare-like verse.
- Write the generation loop with temperature and top-k sampling.
- State concretely how a tiny demonstration model differs from a production LLM, and what is the same in kind.

## Five key takeaways

1. A complete GPT-style model is a short program: ours is 126 lines of PyTorch.
2. Token IDs become vectors, pass through four transformer blocks, and come out as logits: one score per character.
3. Targets are the inputs shifted by one; an untrained model's loss is about ln of the vocabulary size.
4. loss.backward() is the chain rule, automated: at the logits, softmax minus one-hot, divided by N.
5. A tiny model learns the form of its text; a production LLM is the same design at vastly greater scale.

## Review questions

1. **Our vocabulary has 65 tokens. Where does that number come from, and which two layers of the model have a dimension of 65?**

   <details><summary>Answer</summary>

   It is the number of distinct characters in the training text (sorted(set(text))): capital and small letters, punctuation, the space and the line break. The token-embedding table has 65 rows (65 × 128), one per character, and the output projection has 65 outputs (a 65 × 128 matrix), so the logits have shape (B, T, 65): one score per character.

   </details>

2. **For a batch of 64 sequences of 128 characters, what are the shapes of the queries, of the attention scores, and of the attention output?**

   <details><summary>Answer</summary>

   Queries (and keys, and values) after split_heads: (64, 4, 128, 32) — batch, heads, tokens, d_head. Scores q @ k.transpose(-2, -1): (64, 4, 128, 128) — a T × T grid for every head of every sequence. After the heads are joined and passed through W_O, the output is (64, 128, 128), the same shape as the input.

   </details>

3. **Why is the mask applied by setting scores to −∞ before the softmax, rather than by setting weights to zero after it?**

   <details><summary>Answer</summary>

   Softmax turns −∞ into exactly 0 (e to the power −∞ is 0) and shares the whole probability among the allowed tokens, so every row still sums to 1. Zeroing weights after the softmax would leave rows that sum to less than 1 and would have to be renormalised; it would also let the forbidden scores influence the allowed weights through the softmax denominator.

   </details>

4. **Before training, the loss was 4.21. Why is that the value we should expect?**

   <details><summary>Answer</summary>

   With small random weights all 65 logits are close to zero, so the model gives each character a probability of about 1/65. The cross-entropy loss is −ln p(correct) = −ln(1/65) = ln 65 ≈ 4.17. The measured 4.21 is slightly higher because the random logits are not exactly equal.

   </details>

5. **Name three ways in which our tiny GPT differs from a production LLM, and two things that are the same.**

   <details><summary>Answer</summary>

   Different (any three): characters instead of subword tokens; about one megabyte of training text instead of hundreds of billions to trillions of tokens; under a million parameters instead of billions; a context of 128 characters instead of thousands to millions of tokens; a minute and a half on a laptop instead of weeks on large clusters; no fine-tuning, instruction data or human feedback; it learns the form of the text but little meaning. The same: the architecture (embeddings, pre-norm blocks of masked multi-head attention and feed-forward layers with residual connections, output projection) and the training loop (forward, cross-entropy loss, backpropagation, AdamW update), as well as the autoregressive sampling loop.

   </details>

## Exercises

1. In notebooks/ep15_tiny_gpt.ipynb, build the model with GPTConfig(n_layers=1), then with GPTConfig(n_heads=1). Predict each parameter count before you call count_parameters — one of the two answers is a surprise. Then compare the loss after 300 steps.
2. In CausalSelfAttention.forward (python_demos/tiny_gpt/model.py), remove the masked_fill line and train for 300 steps. The loss drops almost to zero. Explain why that is cheating, and what happens when you then generate text.

## New terms in this episode

| Term | Meaning |
|---|---|
| **Character-level tokenizer** | A tokenizer in which every distinct character of the text is one token. Simple, with a tiny vocabulary (65 here), but the model must learn spelling from nothing. |
| **Tiny Shakespeare** | A file of about 1.1 million characters of Shakespeare's plays, customarily used to train small demonstration language models. |
| **Configuration (GPTConfig)** | The hyperparameters that fix the size of the model: vocabulary size, context length, d_model, number of heads and number of blocks. |
| **Context length** | The largest number of tokens the model can take in at once (128 characters here). It is the number of rows in the position-embedding table and the side of the causal mask. |
| **nn.Embedding** | PyTorch's lookup table of learnable vectors: row i is the vector for ID i. Used for both the token table and the position table. |
| **nn.Linear** | PyTorch's linear layer, z = Wx + b, with a learnable weight matrix and (optionally) a bias. |
| **split_heads** | The reshaping step of multi-head attention: view cuts the last dimension d_model into n_heads × d_head, and transpose moves the head dimension forward, giving shape (B, heads, T, d_head). |
| **masked_fill** | A PyTorch operation that overwrites the entries selected by a true/false mask with a given value. Used to set the attention scores of future tokens to −∞. |
| **Shape trace** | A printout of the shape of every intermediate tensor in one forward pass; the quickest way to check that a model is wired correctly. |
| **Sanity check at initialization** | The observation that an untrained model with V possible tokens should have a cross-entropy loss close to ln V; a very different value signals a bug. |
| **Gradient check** | Comparing a gradient computed by automatic differentiation with one computed independently, by a hand-derived formula or by nudging a parameter and measuring the change in the loss. |
| **Gradient at the logits** | For softmax followed by cross-entropy averaged over N positions: ∂L/∂logits = (softmax(logits) − one_hot(target)) / N. Prediction minus target. |
| **torch.multinomial** | A PyTorch function that draws an index at random according to a given probability distribution; the sampling step of text generation. |
| **Checkpoint** | A file holding the trained parameters (here results/checkpoint.pt), from which the model can be rebuilt for generation. |

## References

- Vaswani et al. (2017), "Attention Is All You Need", NeurIPS 2017, arXiv:1706.03762 — the transformer, scaled dot-product and multi-head attention.
- Radford et al. (2019), "Language Models are Unsupervised Multitask Learners", OpenAI — GPT-2: decoder-only, pre-norm; the small model's configuration (50,257 tokens, context 1,024, d_model 768, 12 layers, 12 heads, about 124 million parameters).
- Brown et al. (2020), "Language Models are Few-Shot Learners", NeurIPS 2020, arXiv:2005.14165 — GPT-3: 175 billion parameters, trained on about 300 billion tokens.
- Meta AI (2024), "Introducing Meta Llama 3: The most capable openly available LLM to date", blog post, 18 April 2024, https://ai.meta.com/blog/meta-llama-3/ — "pretrained on over 15T tokens": the basis for "more recent models on trillions".
- Karpathy, A., nanoGPT (https://github.com/karpathy/nanoGPT) and the lecture "Let's build GPT: from scratch, in code, spelled out" — a compact GPT in PyTorch. This episode's tiny GPT was written independently for the course but follows the same well-known structure.
- Karpathy, A. (2015), char-rnn (https://github.com/karpathy/char-rnn) — source of the "tiny Shakespeare" training file, data/tinyshakespeare/input.txt (public-domain text).
- Ba, Kiros & Hinton (2016), "Layer Normalization", arXiv:1607.06450.
- He, Zhang, Ren & Sun (2016), "Deep Residual Learning for Image Recognition", CVPR 2016, arXiv:1512.03385 — residual connections.
- Hendrycks & Gimpel (2016), "Gaussian Error Linear Units (GELUs)", arXiv:1606.08415.
- Loshchilov & Hutter (2019), "Decoupled Weight Decay Regularization", ICLR 2019, arXiv:1711.05101 — AdamW.
- Press & Wolf (2017), "Using the Output Embedding to Improve Language Models", EACL 2017, arXiv:1608.05859 — weight tying (used by GPT-2, not by our tiny model).
- Fan, Lewis & Dauphin (2018), "Hierarchical Neural Story Generation", ACL 2018, arXiv:1805.04833 — top-k sampling.
- PyTorch documentation — torch.nn.Embedding, torch.nn.Linear, torch.nn.functional.cross_entropy, torch.optim.AdamW, torch.multinomial, autograd mechanics; torch.nn.MultiheadAttention and torch.nn.functional.scaled_dot_product_attention (used only as references in checks.py). https://pytorch.org/docs/stable/

Full citations: [`references/bibliography.md`](../../references/bibliography.md)

## Code for this episode


## Next episode

**Putting It All Together: The Complete Architecture of an LLM** — One continuous picture of the whole machine: the inference flow, the training flow, and exactly how the two fit together.
