# Episode 9: Attention: The Breakthrough Idea

*Module 3 · From neural networks to transformers*

> How every token learns to look at the others — and why that changes everything

## Learning objectives

- Explain why the meaning of a token depends on its context, and why a network applied to each token separately can never capture that.
- Describe attention as a soft lookup: a query is compared with every key, and the matches decide how much of each value is taken.
- State what the query, key and value vectors of a token are for, and how self-attention computes them with three learned matrices: q = W_Q x, k = W_K x, v = W_V x.
- Compute attention scores with the dot product, and explain why they are divided by √d_k before the softmax.
- Read the formula Attention(Q, K, V) = softmax(QKᵀ / √d_k) V, naming every symbol, every operation and every shape.
- Work a complete numerical example by hand: scores, scaled scores, attention weights and the weighted sum of values.
- Read an attention matrix (rows look, columns are looked at, each row sums to 1) and explain how the weights change with context.
- Implement scaled dot-product attention and self-attention in a few lines of PyTorch.

## Five key takeaways

1. An embedding is the same in every sentence; attention lets each token gather information from the others.
2. Every token gets a query, a key and a value, each computed from its vector by a learned matrix.
3. The dot product of a query and a key scores relevance; dividing by √d_k keeps the scores in a range where softmax can learn.
4. Softmax turns each row of scores into attention weights: positive, and summing to one.
5. Each token's output is a weighted sum of all the values: Attention(Q, K, V) = softmax(QKᵀ / √d_k) V.

## Review questions

1. **Why can a network applied to each token separately never tell the two meanings of "bank" apart?**

   <details><summary>Answer</summary>

   Because such a network is a function of one vector only. The token "bank" has the same embedding in both sentences, so the network receives the same input and must produce the same output. The information that distinguishes the meanings is in the neighbouring tokens, which the network never sees.

   </details>

2. **What are a token's query, key and value for, and where do they come from?**

   <details><summary>Answer</summary>

   The query says what the token is looking for; the key is what the token offers, the label other tokens match against; the value is the information it hands over when it is attended to. In self-attention all three are computed from the token's own vector x by three learned matrices: q = W_Q x, k = W_K x, v = W_V x.

   </details>

3. **In QKᵀ, what does the entry in row i and column j mean, and what shape is the result?**

   <details><summary>Answer</summary>

   It is the dot product of the query of token i with the key of token j: the score for how relevant token j is to token i. Q is T × d_k and Kᵀ is d_k × T, so the result is T × T — one score for every (query token, key token) pair.

   </details>

4. **Why are the scores divided by √d_k before the softmax?**

   <details><summary>Answer</summary>

   A dot product is a sum of d_k terms, so its typical size grows like √d_k. Large scores push softmax towards putting almost all weight on one token, where its gradients are tiny and learning is slow. Dividing by √d_k keeps the spread of the scores at about 1 whatever the dimension.

   </details>

5. **One token's attention weights are 0.5, 0.5 and 0. What is its output?**

   <details><summary>Answer</summary>

   The weighted sum of the value vectors with those weights: half of the first value vector plus half of the second, and nothing of the third — the average of the first two values.

   </details>

## Exercises

1. By hand, recompute the attention weights of "cat" in the tiny example without dividing by √d_k: apply softmax directly to its scores 2, 4 and 0. Is the row more peaked or less peaked than 0.187, 0.768, 0.045? Then check your numbers with python_demos/ep09_attention.py.
2. Open notebooks/ep09_attention.ipynb. In the self-attention section, change the number of tokens from 5 to 12. Before you run it, predict the new shape of Q, of the attention weights and of the output — and which shapes do not change at all.

## New terms in this episode

| Term | Meaning |
|---|---|
| **Context** | The other tokens in the sequence. The meaning of a token generally depends on them. |
| **Attention** | A mechanism that lets each token gather information from other tokens, taking more from the ones that are relevant to it. |
| **Self-attention** | Attention in which the queries, keys and values are all computed from the same sequence of token vectors, so the tokens of a sequence attend to each other. |
| **Query (q)** | The vector that represents what a token is looking for. One row of the matrix Q. |
| **Key (k)** | The vector that represents what a token offers; queries are compared against keys. One row of the matrix K. |
| **Value (v)** | The vector of information a token hands over to the tokens that attend to it. One row of the matrix V. |
| **W_Q, W_K, W_V** | The three learned weight matrices that turn a token vector x into its query, key and value: q = W_Q x, k = W_K x, v = W_V x. |
| **Attention score** | The dot product of one token's query with another token's key; a measure of relevance before normalisation. All scores together form QKᵀ, a T × T matrix. |
| **d_k** | The number of entries in each query and key vector. (d_v is the number of entries in each value vector.) |
| **Scaled dot-product attention** | Attention(Q, K, V) = softmax(QKᵀ / √d_k) V: dot-product scores, divided by √d_k, turned into weights by softmax, used to take weighted sums of the values. |
| **Attention weights** | The result of applying softmax to one token's row of scaled scores: positive numbers that sum to 1, saying how much of each token's value to take. |
| **Attention matrix** | The T × T grid of attention weights. Row i belongs to the token doing the looking; column j to the token being looked at; every row sums to 1. Often drawn as a heatmap. |
| **Recurrent neural network (RNN)** | An older architecture for sequences that processes tokens one after another, carrying information forward step by step. |

## References

- Vaswani et al. (2017), "Attention Is All You Need", NeurIPS 2017, arXiv:1706.03762 — scaled dot-product attention; the reason given for the 1/√d_k scaling (section 3.2.1); the transformer.
- Bahdanau, Cho & Bengio (2015), "Neural Machine Translation by Jointly Learning to Align and Translate", ICLR 2015, arXiv:1409.0473 — attention introduced for translation.
- Uszkoreit (2017), "Transformer: A Novel Neural Network Architecture for Language Understanding", Google Research blog, 31 August 2017 — the "animal … street … it" sentence pair and the observed shift of attention in a trained English-to-French transformer. (The weights drawn in this episode are illustrative, not taken from that model.)
- PyTorch documentation, torch.nn.functional.scaled_dot_product_attention and torch.nn.Linear — https://pytorch.org/docs/stable/
- Radford et al. (2019), "Language Models are Unsupervised Multitask Learners" — GPT-2 (64 dimensions per attention head in the small model).

Full citations: [`references/bibliography.md`](../../references/bibliography.md)

## Code for this episode

- [`code/build_notebook.py`](code/build_notebook.py)
- [`code/ep09_attention.py`](code/ep09_attention.py)

## Next episode

**Multi-Head Attention and the Transformer Block** — Several attention heads side by side, the mask that hides the future, and the complete transformer block assembled around them.
