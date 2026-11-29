# Episode 16: Putting It All Together: The Complete Architecture of an LLM

*Module 5 · Building it and putting it together*

> One diagram, two flows: how a language model writes, how it learned, and how the two are connected

## Learning objectives

- Trace the inference flow from beginning to end: text, tokens, token IDs, embeddings, positional information, transformer blocks, logits, softmax, next-token selection, generated text.
- State what happens at each stage, the formula that does it, and the shape of the tensor it produces (GPT-2 small numbers).
- Describe the inside of one transformer block: normalization, masked multi-head attention, the feed-forward network and the two residual connections.
- Trace the training flow: training data, tokenization, forward pass, loss, backpropagation, gradient updates, trained parameters.
- Explain exactly how the two flows are related: the same forward pass through the same parameters; training writes the parameters, inference reads them.
- Place fine-tuning, LoRA, quantization, distillation and retrieval on that picture.
- Restate the neural-network foundations as one chain: neuron, layer, forward propagation, loss, backpropagation, gradient descent.
- Explain to another person, in about a minute, how a large language model works, and name what the course left open.

## Five key takeaways

1. An LLM is one function: tokens in, a probability for every possible next token out.
2. Text becomes token IDs, then vectors, which climb through blocks of attention and feed-forward layers.
3. Logits become probabilities through softmax; one token is chosen, appended, and the pass runs again.
4. Training runs the same forward pass on known text, then adds a loss, backpropagation and an update.
5. Training writes the parameters; inference reads them. The rest is weighted sums and the chain rule.

## Review questions

1. **What goes into one forward pass of a language model, and what comes out?**

   <details><summary>Answer</summary>

   A sequence of token IDs goes in. Logits come out: one raw score for every token in the vocabulary (at every position; the last position is the one used to continue the text). Softmax turns those logits into a probability distribution over the next token.

   </details>

2. **In softmax(QKᵀ / √d_k) V, what is the job of each of the four parts?**

   <details><summary>Answer</summary>

   QKᵀ scores every query against every key with a dot product (how relevant is each token to each other token). Dividing by √d_k keeps the scores in a range where softmax still learns. Softmax, applied row by row, turns each token's scores into attention weights that are positive and sum to one. Multiplying by V gives each token a weighted sum of the value vectors.

   </details>

3. **Why does a transformer block add each sublayer's output to its input, instead of replacing the input?**

   <details><summary>Answer</summary>

   The residual connection x + f(x) keeps the information the vector already carries, so each sublayer only has to compute a correction. It also gives gradients a direct path backward through the whole stack, which is what makes very deep networks trainable.

   </details>

4. **What do the training flow and the inference flow share, and what does training add?**

   <details><summary>Answer</summary>

   They share the same forward pass through the same parameters, from token IDs to logits. Training runs it on text whose next token is known, and adds three things: a loss (cross-entropy against the known token), a backward pass (backpropagation), and an update that changes the parameters. Inference runs only the forward pass, with the parameters frozen, and feeds its own output back in.

   </details>

5. **Follow a single weight through one training step. How does it get its gradient, and how is it updated?**

   <details><summary>Answer</summary>

   The forward pass uses the weight to compute the logits; softmax and cross-entropy turn them into one loss, L. Backpropagation applies the chain rule from the loss backward, multiplying local derivatives along the path to that weight, which gives ∂L/∂w. The update subtracts a small multiple of it: w ← w − η·∂L/∂w (AdamW rescales the step per parameter). We subtract because the gradient points in the direction that increases the loss.

   </details>

## Exercises

1. Explain the full pipeline out loud in three minutes, using only the diagram: first the inference flow, from text to generated text; then the training flow; then how the two are related. Record yourself, and check that you named every stage.
2. Run python_demos/ep16_two_flows.py and find the one forward function that both flows call. Then modify the tiny GPT from Episode 15: change the number of blocks, the heads or the width, and watch the parameter count, the shapes and the loss.

## New terms in this episode

| Term | Meaning |
|---|---|
| **Inference flow** | The path a prompt takes through a trained model: text → tokens → token IDs → embeddings (+ positions) → transformer blocks → logits → softmax → next-token selection → generated text, repeated once per generated token. Parameters are only read. |
| **Training flow** | The path that sets the parameters: training data → tokenization → forward pass → loss → backpropagation → gradient update, repeated over the whole dataset. Parameters are written. |
| **Shared forward pass** | The computation from token IDs to logits. It is the same function, with the same parameters, in training and in inference. |
| **Unembedding matrix** | The matrix that turns the final vector into one logit per vocabulary token (shape vocabulary × d_model). GPT-2 reuses the embedding matrix E for it (weight tying). |
| **Frozen parameters** | Parameters that are used but not changed. At inference every parameter is frozen. |
| **Interpretability** | The research field that tries to explain what the learned parameters of a neural network actually compute. |
| **Evaluation** | Measuring how well a model performs: on held-out text, on benchmarks, and on the tasks people actually use it for. |
| **Alignment** | Work on making a model's behaviour match what its developers and users intend, including avoiding harmful behaviour. |
| **Multimodal model** | A model that takes in or produces more than text, for example images or audio, usually by turning them into vectors that enter the same kind of transformer. |
| **Agent** | A system that runs a language model in a loop with tools: the model's output can request actions (a search, a calculation, running code) whose results are added to its input. |

## References

- Vaswani et al. (2017), "Attention Is All You Need", NeurIPS 2017, arXiv:1706.03762 — the transformer; scaled dot-product and multi-head attention. Recommended as the first paper to read after this course.
- Goodfellow, Bengio & Courville (2016), "Deep Learning", MIT Press, https://www.deeplearningbook.org — the foundations in depth: feed-forward networks, back-propagation, optimisation, regularisation.
- PyTorch documentation, https://pytorch.org/docs/stable/ — torch.nn.Embedding, torch.nn.LayerNorm, torch.nn.functional.cross_entropy, torch.optim.AdamW, autograd mechanics, as used in the demo code.
- Radford et al. (2019), "Language Models are Unsupervised Multitask Learners" — GPT-2; the small model (d_model 768, 12 layers, 12 heads, 50,257-token vocabulary, 1,024-token context) used for every tensor shape in this episode.
- Rumelhart, Hinton & Williams (1986), "Learning representations by back-propagating errors", Nature 323 — backpropagation.
- Loshchilov & Hutter (2019), "Decoupled Weight Decay Regularization", ICLR 2019, arXiv:1711.05101 — AdamW.
- He, Zhang, Ren & Sun (2016), "Deep Residual Learning for Image Recognition", CVPR 2016, arXiv:1512.03385 — residual connections.
- Elhage et al. (2021), "A Mathematical Framework for Transformer Circuits", Anthropic, https://transformer-circuits.pub/2021/framework/index.html — an entry point to interpretability research.
- Hu et al. (2022), "LoRA: Low-Rank Adaptation of Large Language Models", ICLR 2022, arXiv:2106.09685; Lewis et al. (2020), "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", NeurIPS 2020, arXiv:2005.11401 — the Episode 14 techniques placed on the two-flows picture.
- Karpathy, nanoGPT, https://github.com/karpathy/nanoGPT — a compact GPT implementation to study and extend after rebuilding the course's tiny GPT.

Full citations: [`references/bibliography.md`](../../references/bibliography.md)

## Code for this episode

- [`code/ep16_two_flows.py`](code/ep16_two_flows.py)
