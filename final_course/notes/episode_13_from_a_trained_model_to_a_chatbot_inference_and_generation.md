# Episode 13: From a Trained Model to a Chatbot: Inference and Generation

*Module 4 · How LLMs are trained and used*

> How frozen parameters turn a prompt into text, one token at a time — and the cache that makes it fast

## Learning objectives

- Define inference and state three ways it differs from training: frozen parameters, no loss or backward pass, and the model's own output fed back in instead of the true text.
- Describe the two phases of answering a prompt: prefill (the whole prompt in one parallel pass) and decode (one token per forward pass), and explain the autoregressive loop.
- Explain how a chat template flattens a conversation into one token sequence, so that a chatbot is still next-token prediction.
- Apply greedy decoding, temperature, top-k sampling, top-p (nucleus) sampling and a repetition penalty to a set of logits by hand, and say what each one is for.
- Read the temperature formula pᵢ = e^(zᵢ/T) / Σⱼ e^(zⱼ/T), naming every symbol, and predict what T < 1 and T > 1 do to a distribution.
- Explain how generation ends (stop token, maximum length) and what the context window is.
- Explain why generating text is computationally expensive.
- Explain what the KV cache stores, why the stored keys and values never change, how much work it saves, and what it costs in memory.

## Five key takeaways

1. Inference is the forward pass with frozen parameters: no loss, no gradients, and the model continues from its own output.
2. The prompt is read in one parallel prefill pass; after that, each forward pass adds one token.
3. Temperature divides the logits by T before softmax; top-k and top-p cut off the unlikely tail.
4. Generation ends at a stop token or a length limit, and everything must fit in the context window.
5. The KV cache stores every layer's keys and values, so each step computes only the newest token's row.

## Review questions

1. **Name three ways in which inference differs from training.**

   <details><summary>Answer</summary>

   The parameters are frozen (nothing is updated). There is no loss and no backward pass, because there is no correct answer to compare against. And beyond the prompt there is no true text to feed in (no teacher forcing): each token the model produces is appended to the input, and the model continues from its own output.

   </details>

2. **Why can the prompt be processed in a single pass, while the answer needs one pass per token?**

   <details><summary>Answer</summary>

   All tokens of the prompt already exist, and attention processes all positions of a sequence in parallel, so one forward pass (prefill) handles the whole prompt. The answer does not exist yet: token n + 1 can only be chosen after token n has been chosen and fed back in, so decoding is sequential, one forward pass per new token.

   </details>

3. **Two tokens have logits 2 and 0. What happens to their probabilities when the temperature goes from 1 to 2?**

   <details><summary>Answer</summary>

   At T = 1 the probabilities are softmax(2, 0) = 0.881 and 0.119. At T = 2 the logits are divided by 2, giving 1 and 0, and softmax gives 0.731 and 0.269. The gap between the logits is halved, so the distribution is flatter: the likely token loses probability and the unlikely one gains.

   </details>

4. **How do top-k and top-p differ when the model is very confident about the next token?**

   <details><summary>Answer</summary>

   Top-k always keeps exactly k tokens, however the probability is spread. Top-p keeps the smallest set whose cumulative probability reaches p, so when one or two tokens already hold almost all the probability, the nucleus shrinks to those one or two tokens; when the model is unsure it widens.

   </details>

5. **Why do the keys and values of earlier tokens never change during generation, and what does the KV cache do with that fact?**

   <details><summary>Answer</summary>

   Because of the causal mask, a token attends only to itself and earlier tokens, so its vector in every layer depends only on tokens up to its own position. Appending a token therefore cannot change any earlier token's vector, nor the key and value computed from it. The KV cache stores those keys and values for every layer; each decoding step computes the query, key and value of the newest token only, appends its key and value, and attends over the cache.

   </details>

## Exercises

1. By hand: a model gives four tokens the probabilities 0.5, 0.3, 0.15 and 0.05. Apply top-k with k = 3, and then top-p with p = 0.75. Which tokens survive each time, and what are the renormalised probabilities? Check your answer with section 12 of python_demos/ep13_sampling_and_kv_cache.py.
2. Run python_demos/ep13_sampling_and_kv_cache.py. In section 11, raise the number of generated tokens from 59 to 250 (keep it below the model's maximum length of 512). Before you run it, predict how the two counts of attention scores, and their ratio, will change.

## New terms in this episode

| Term | Meaning |
|---|---|
| **Inference** | Using a trained model: running the forward pass with frozen parameters to produce predictions. No loss, no backward pass, no updates. |
| **Prefill (prompt processing)** | The first phase of answering a prompt: all prompt tokens go through the model in one parallel forward pass, which yields the first next-token distribution and fills the KV cache. |
| **Decode phase** | The second phase of generation: one forward pass per new token. |
| **Autoregressive generation** | Generating a sequence one token at a time, each new token being appended to the input for the next step: the model continues from its own output. |
| **Greedy decoding** | Always selecting the most probable next token (the argmax). Deterministic; tends to be repetitive. |
| **Sampling** | Choosing the next token at random, each token with a chance equal to its probability. |
| **Temperature (T)** | A positive number that divides the logits before softmax: pᵢ = e^(zᵢ/T) / Σⱼ e^(zⱼ/T). T < 1 sharpens the distribution, T > 1 flattens it, T → 0 approaches greedy decoding. |
| **Top-k sampling** | Keep the k most probable tokens, renormalise their probabilities so they sum to 1, and sample from them. |
| **Top-p (nucleus) sampling** | Keep the smallest set of most-probable tokens whose cumulative probability reaches p (the nucleus), renormalise, and sample. The size of the set adapts to the model's confidence. |
| **Repetition penalty** | A number slightly above 1 used to lower the logits of tokens that already appear in the text: a common rule divides positive logits by it and multiplies negative logits by it. |
| **Stop token (end-of-sequence token)** | A special vocabulary entry meaning "the text ends here". When it is selected, generation stops. In GPT-2 it is <|endoftext|>, id 50256. |
| **Maximum length (max new tokens)** | A limit on the number of tokens generated in one response; generation is cut off when it is reached. |
| **Chat template** | The recipe that flattens a conversation (system text, user and assistant turns) into one token sequence, using special marker tokens for the start, end and speaker of each turn. |
| **Context window** | The maximum number of tokens a model can attend to at once: the prompt plus everything generated so far. 1,024 tokens for GPT-2 small. |
| **KV cache** | A store, kept for every layer during generation, of the key and value vectors of all tokens processed so far. With it, a decoding step computes only the newest token's query, key and value. |
| **Time to first token** | The delay between sending a prompt and receiving the first token of the answer; dominated by prefill. |
| **Tokens per second** | The rate at which the decode loop produces tokens once the answer has started. |

## References

- Vaswani et al. (2017), "Attention Is All You Need", NeurIPS 2017, arXiv:1706.03762 — the transformer; autoregressive decoding with masked self-attention.
- Radford et al. (2019), "Language Models are Unsupervised Multitask Learners" — GPT-2: 12 layers, 12 heads, d_model 768, context 1,024 tokens, ≈124M parameters; the <|endoftext|> token (id 50256, checked with the tiktoken GPT-2 encoding).
- Fan, Lewis & Dauphin (2018), "Hierarchical Neural Story Generation", ACL 2018, arXiv:1805.04833 — top-k sampling.
- Holtzman, Buys, Du, Forbes & Choi (2020), "The Curious Case of Neural Text Degeneration", ICLR 2020, arXiv:1904.09751 — nucleus (top-p) sampling; the repetitiveness of likelihood-maximising decoding.
- Keskar, McCann, Varshney, Xiong & Socher (2019), "CTRL: A Conditional Transformer Language Model for Controllable Generation", arXiv:1909.05858 — the repetition penalty (the divide-positive / multiply-negative form shown here is the one used in the Hugging Face Transformers library).
- Hugging Face Transformers documentation, "Text generation strategies" and "Chat templates" — https://huggingface.co/docs/transformers/ (the ChatML-style template shown was checked against a locally stored Qwen2.5 tokenizer).
- All next-token distributions in this episode are illustrative and are produced by python_demos/ep13_sampling_and_kv_cache.py; they are not the output of a trained model.

Full citations: [`references/bibliography.md`](../../references/bibliography.md)

## Code for this episode

- [`code/ep13_sampling_and_kv_cache.py`](code/ep13_sampling_and_kv_cache.py)

## Next episode

**Modern LLM Techniques and Advanced Architecture** — Mixture of experts, leaner attention, LoRA fine-tuning, quantisation and retrieval: the techniques behind today's largest models.
