# Episode 12: How an LLM Is Actually Trained

*Module 4 · How LLMs are trained and used*

> From a stream of text to one training iteration, repeated a million times

## Learning objectives

- Describe the pretraining pipeline: collecting, cleaning, deduplicating and filtering text, and tokenizing it into one long stream of token ids.
- Build input and target sequences from that stream by shifting one position, and explain why a sequence of T tokens gives T training examples in one forward pass.
- Define next-token prediction, causal language modeling and teacher forcing.
- Follow one complete training iteration: forward pass, logits of shape (B, T, vocabulary), cross-entropy averaged over every position, backward pass, AdamW update.
- Predict the loss of an untrained model, ln(vocabulary size), and convert a loss into a perplexity.
- Explain learning-rate warm-up and decay, gradient clipping and gradient accumulation.
- Use validation loss and checkpoints, and describe data parallelism and mixed precision at a high level.
- Say what a parameter is, and why the number of parameters is far larger than the number of neurons.

## Five key takeaways

1. Text is collected, cleaned and tokenized into one long stream; a model can only learn what its data contains.
2. Targets are the inputs shifted by one, so T tokens give T training examples in one forward pass.
3. One iteration: forward pass, cross-entropy averaged over every position, backward pass, AdamW update.
4. A fresh model's loss is about ln(vocabulary size); warm-up, validation and checkpoints keep long runs on track.
5. A parameter is one number, a connection strength; parameters vastly outnumber neurons.

## Review questions

1. **How are the targets built from the inputs, and why does one sequence of T tokens give T training examples?**

   <details><summary>Answer</summary>

   The targets are the same text shifted by one position: the target at position t is the token that actually follows input t. For the inputs [464, 3797, 3332, 319, 262] (The cat sat on the) the targets are [3797, 3332, 319, 262, 2603] (cat sat on the mat). Because of the causal mask, position t sees only tokens 1…t, so each of the T positions is a separate prediction with its own answer — all computed in one forward pass.

   </details>

2. **What is teacher forcing?**

   <details><summary>Answer</summary>

   During training the model is always fed the true previous tokens from the text, never its own earlier guesses. Even if it would have predicted a wrong token at position 1, position 2 receives the real token. This keeps every position a clean, independent exercise and lets all positions be computed in parallel.

   </details>

3. **A model has a vocabulary of 50,257 tokens. What loss do you expect before any training, and why?**

   <details><summary>Answer</summary>

   About ln(50,257) ≈ 10.82. A freshly initialised model gives every token almost the same probability, about 1/50,257, so the cross-entropy −ln p(correct) is ln(50,257). The perplexity, e^loss, is then about 50,257. (The demo's untrained model measures 10.89.) A value far from this points to a bug.

   </details>

4. **What does gradient accumulation do, and when is it useful?**

   <details><summary>Answer</summary>

   It runs several small batches, lets their gradients add up without updating, and only then takes one optimizer step. With each small loss divided by the number of batches, the summed gradient equals the gradient of one large batch (in the demo, 4 batches of 8 match 1 batch of 32 up to rounding). It is used when the desired batch does not fit in memory.

   </details>

5. **A layer has 768 inputs and 3,072 neurons. How many weights does it have, and what does that tell you about parameters and neurons?**

   <details><summary>Answer</summary>

   768 × 3,072 = 2,359,296 weights (plus 3,072 biases). Every neuron has one weight per input, so parameters count connections, not units. GPT-2 small has only 12 × 3,072 = 36,864 feed-forward hidden units, but 124,439,808 parameters.

   </details>

## Exercises

1. By hand: a model has a vocabulary of 1,000 tokens. What loss should it show before any training, and what is its perplexity? If training brings the loss down to 2.3, what is the perplexity then?
2. Run python_demos/ep12_training_step.py. Then edit PLACES_ON so that the cat prefers the sofa, train again, and check that the prediction after “The cat sat on the” follows the new data.

## New terms in this episode

| Term | Meaning |
|---|---|
| **Pretraining** | The first and largest stage of training an LLM: learning next-token prediction on an enormous general text corpus, starting from random parameters. |
| **Training corpus** | The collection of text a model is trained on, after cleaning, deduplication and filtering. |
| **Deduplication** | Removing documents (or passages) that occur more than once in the collected text. |
| **Token stream** | The whole tokenized corpus as one long sequence of token ids, from which training sequences are cut. |
| **Context length (T)** | The number of tokens in one training sequence; also the longest input the model can read. |
| **Input and target sequences** | A window of T tokens from the stream (the inputs) and the same window shifted by one position (the targets): the target at each position is the token that actually came next. |
| **Next-token prediction** | The training objective of an LLM: at every position, predict the token that follows. |
| **Causal language modeling** | Next-token prediction in which each prediction may depend only on earlier tokens (enforced by the causal mask). |
| **Teacher forcing** | Feeding the model the true previous tokens during training, never its own earlier predictions. |
| **Perplexity** | e raised to the cross-entropy loss; roughly, the number of equally likely tokens the model is choosing among. |
| **Learning-rate warm-up** | Increasing the learning rate from near zero over the first training steps, while a freshly initialised model still produces large, unreliable gradients. |
| **Learning-rate decay (cosine schedule)** | Lowering the learning rate smoothly after warm-up, here along half a cosine wave, so that late steps are small. |
| **Gradient clipping** | If the length (norm) of the whole gradient exceeds a limit, scaling the gradient down to that limit; the direction is unchanged. |
| **Gradient accumulation** | Adding up the gradients of several small batches before one optimizer step, to emulate a larger batch. |
| **Validation loss** | The loss measured on held-out text that the model never trains on; used to detect overfitting. |
| **Checkpoint** | A saved snapshot of a training run: all parameters, the optimizer's state and the step number, from which training can resume. |
| **Data parallelism** | Distributed training in which every GPU holds a copy of the model, processes part of the batch, and the gradients are combined into one update. |
| **Mixed precision** | Doing much of the arithmetic of training in 16-bit rather than 32-bit floating-point numbers, to save memory and time. |
| **Parameter** | One learnable number: an entry of a weight matrix, a bias vector or an embedding table. A connection strength, not a neuron. |

## References

- Radford, Wu, Child, Luan, Amodei & Sutskever (2019), "Language Models are Unsupervised Multitask Learners" (GPT-2) — the 50,257-token vocabulary and the 124M-parameter small model used as the reference configuration.
- Brown et al. (2020), "Language Models are Few-Shot Learners" (GPT-3), NeurIPS 2020, arXiv:2005.14165 — filtered web text, books and Wikipedia as training data; about 300 billion training tokens.
- Bengio, Ducharme, Vincent & Jauvin (2003), "A Neural Probabilistic Language Model", JMLR 3 — training a neural network on next-word prediction with cross-entropy.
- Vaswani et al. (2017), "Attention Is All You Need", NeurIPS 2017, arXiv:1706.03762 — shifted targets with a causal mask; learning-rate warm-up.
- Williams & Zipser (1989), "A Learning Algorithm for Continually Running Fully Recurrent Neural Networks", Neural Computation 1(2) — the origin of teacher forcing.
- Goodfellow, Bengio & Courville (2016), "Deep Learning", MIT Press — chapter 8 (optimization) and section 10.2.1 (teacher forcing).
- Jelinek, Mercer, Bahl & Baker (1977), "Perplexity — a measure of the difficulty of speech recognition tasks", Journal of the Acoustical Society of America 62(S1).
- Loshchilov & Hutter (2019), "Decoupled Weight Decay Regularization", ICLR 2019, arXiv:1711.05101 — AdamW.
- Loshchilov & Hutter (2017), "SGDR: Stochastic Gradient Descent with Warm Restarts", ICLR 2017, arXiv:1608.03983 — cosine learning-rate decay.
- Pascanu, Mikolov & Bengio (2013), "On the difficulty of training recurrent neural networks", ICML 2013, arXiv:1211.5063 — gradient clipping.
- Micikevicius et al. (2018), "Mixed Precision Training", ICLR 2018, arXiv:1710.03740.
- Karpathy (2019), "A Recipe for Training Neural Networks", https://karpathy.github.io/2019/04/25/recipe/ — verifying the loss at initialisation; and nanoGPT, https://github.com/karpathy/nanoGPT — a compact GPT training loop.
- PyTorch documentation — torch.nn.functional.cross_entropy, torch.optim.AdamW, torch.nn.utils.clip_grad_norm_, and "Saving and Loading Models", https://pytorch.org/docs/stable/

Full citations: [`references/bibliography.md`](../../references/bibliography.md)

## Code for this episode

- [`code/ep12_training_step.py`](code/ep12_training_step.py)

## Next episode

**From a Trained Model to a Chatbot: Inference and Generation** — The parameters are trained and frozen. Next: how the model writes text one token at a time — sampling, temperature, and the cache that makes it fast.
