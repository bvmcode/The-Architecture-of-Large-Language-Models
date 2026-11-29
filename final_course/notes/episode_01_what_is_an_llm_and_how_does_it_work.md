# Episode 1: What Is an LLM and How Does It Work?

*Module 1 · Understanding what an LLM actually is*

> A mental model of the whole system, before we open it up

## Learning objectives

- Place large language models on the map: artificial intelligence, machine learning, deep learning.
- Describe a neural network as a function with adjustable parameters.
- Explain what a token is and what it means to predict the next token.
- Explain what makes a language model "large": parameters, data and compute.
- Distinguish training (parameters change) from inference (parameters frozen).
- Trace a prompt through the system: tokens, embeddings, transformer layers, probabilities, next token, and the generation loop.

## Five key takeaways

1. An LLM is a neural network: a mathematical function with billions of adjustable parameters, trained on text.
2. It reads and writes tokens — chunks of text, each represented by a number.
3. Its one job is to output a probability for every possible next token.
4. Training adjusts the parameters so real text becomes more probable; inference uses the frozen parameters.
5. Generation is a loop: predict one token, append it to the input, and run the model again.

## Review questions

1. **In one sentence, what does a language model compute?**

   <details><summary>Answer</summary>

   Given a sequence of tokens, it computes a probability for every token in its vocabulary being the next one.

   </details>

2. **What is a token, and why is it not the same thing as a word?**

   <details><summary>Answer</summary>

   A token is a chunk of text from a fixed vocabulary. Common words are single tokens, but rare or long words are split into several pieces, and punctuation and leading spaces are part of tokens too.

   </details>

3. **What three things make a language model "large"?**

   <details><summary>Answer</summary>

   The number of parameters (millions to hundreds of billions), the amount of training text (hundreds of billions of tokens or more), and the compute needed to train it.

   </details>

4. **What changes inside the model during training but not during inference?**

   <details><summary>Answer</summary>

   The parameters (the weights). Training repeatedly adjusts them to reduce the loss; at inference they are frozen and only used.

   </details>

5. **Why does a chatbot's answer appear one piece at a time?**

   <details><summary>Answer</summary>

   Because generation is autoregressive: each pass through the network produces a single token, which is appended to the input before the network runs again.

   </details>

## Exercises

1. Pick any sentence and stop halfway. Write down your own top three guesses for the next word and give each a probability so that, with an "everything else" bucket, they sum to 100%. You have just done by hand what a language model outputs.
2. Run python_demos/ep01_next_token_loop.py. It builds a tiny next-token predictor by counting which word follows which, then generates text with the same predict–append–repeat loop an LLM uses. Change the starting word and the random seed and compare the outputs.

## New terms in this episode

| Term | Meaning |
|---|---|
| **Artificial intelligence (AI)** | Any technique that lets computers perform tasks we associate with intelligence. |
| **Machine learning** | Building systems whose behaviour is learned from examples rather than written as explicit rules. |
| **Deep learning** | Machine learning with neural networks that have many layers. |
| **Neural network** | A mathematical function built from layers of simple units (neurons) whose behaviour is set by adjustable numbers called parameters. |
| **Parameter** | One of the adjustable numbers (weights and biases) inside a neural network; learning means finding good values for them. |
| **Language model** | A model that assigns probabilities to what text comes next, given the text so far. |
| **Large language model (LLM)** | A language model with a very large number of parameters, trained on a very large amount of text. |
| **Token** | A chunk of text — a word, part of a word, or punctuation — that is the unit a language model reads and writes. |
| **Token ID** | The integer that identifies a token in the model's vocabulary. |
| **Vocabulary** | The fixed list of all tokens a model knows; typically tens of thousands to a few hundred thousand entries. |
| **Training** | The process of repeatedly adjusting a model's parameters so its predictions on training data improve. |
| **Loss** | A number measuring how wrong a prediction was; training tries to make it small. |
| **Inference** | Using a trained model, with its parameters frozen, to make predictions. |
| **Embedding** | A vector (list of numbers) that represents a token inside the model. |
| **Transformer** | The neural network architecture used by modern LLMs: a stack of layers built around the attention mechanism. |
| **Attention** | The mechanism that lets each token gather information from other tokens in the sequence. |
| **Autoregressive generation** | Producing text one token at a time, feeding each generated token back in as input for the next prediction. |

## References

- Vaswani et al. (2017), "Attention Is All You Need" — the transformer architecture.
- Radford et al. (2019), "Language Models are Unsupervised Multitask Learners" — GPT-2 (124M parameters in its smallest version; 50,257-token vocabulary).
- Brown et al. (2020), "Language Models are Few-Shot Learners" — GPT-3 (175 billion parameters; trained on about 300 billion tokens).
- Goodfellow, Bengio & Courville (2016), "Deep Learning", chapter 1 — AI, machine learning and deep learning.

Full citations: [`references/bibliography.md`](../../references/bibliography.md)

## Code for this episode

- [`code/ep01_next_token_loop.py`](code/ep01_next_token_loop.py)

## Next episode

**The Mathematics You Need to Understand Neural Networks** — Vectors, matrices, derivatives and probability — only the parts we will actually use, each one tied to its job inside an LLM.
