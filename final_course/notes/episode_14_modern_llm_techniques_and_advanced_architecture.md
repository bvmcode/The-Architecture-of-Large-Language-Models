# Episode 14: Modern LLM Techniques and Advanced Architecture

*Module 4 · How LLMs are trained and used*

> A map of what today's systems add — to the architecture, to training, and to deployment

## Learning objectives

- Sort any modern LLM technique into one of three boxes — architecture of the base model, training and fine-tuning, or deployment — and explain why the distinction matters.
- State what scaling laws say: loss falls smoothly, roughly as a power law, with parameters, data and compute, and for a fixed compute budget model size and data should grow together.
- Explain a Mixture of Experts layer: experts, the router, top-k routing, sparse activation, the routing equation g = softmax(W_r x), and its trade-offs.
- Describe multi-query and grouped-query attention with tensor shapes, and compute how much they shrink the KV cache.
- Explain at a conceptual level why FlashAttention is faster and uses less memory while giving exactly the same result.
- Distinguish supervised fine-tuning, preference optimization (DPO) and RLHF, and draw the RLHF loop with its reward model and its penalty for drifting.
- Write the LoRA update W′ = W + B·A, and count frozen and trainable numbers for a given matrix size and rank.
- Quantize a small matrix by hand, describe distillation with soft targets, and explain why retrieval-augmented generation changes the input rather than the model.

## Five key takeaways

1. Loss falls roughly as a power law as parameters, data and compute grow; model size and data should grow together.
2. Mixture of experts runs only a few experts per token; shared keys and values shrink the KV cache.
3. Fine-tuning continues training on narrower data: instructions, human preferences, or RLHF.
4. LoRA freezes W and trains a low-rank update B·A: about 2% as many numbers at rank 8.
5. Quantization, distillation and RAG make a finished model cheaper or better informed. No model uses every technique.

## Review questions

1. **For a fixed compute budget, why is the largest possible model not the best choice?**

   <details><summary>Answer</summary>

   Training compute is roughly proportional to parameters × training tokens. With the budget fixed, a larger model can only be trained on fewer tokens, so it ends up under-trained; a very small model sees plenty of data but lacks capacity. Hoffmann et al. (2022) found the lowest loss in between: model size and data should be scaled up together (in their experiments, about 20 training tokens per parameter).

   </details>

2. **In a mixture-of-experts layer with 8 experts and top-2 routing, what fraction of the expert parameters does one token use — and what must still be stored?**

   <details><summary>Answer</summary>

   2 of 8 experts run, so one token uses 2/8 = 25% of the expert parameters (sparse activation). But all 8 experts, plus the router, must still be held in memory, because the next token may be routed to any of them.

   </details>

3. **What do the heads share in grouped-query attention, and why does that shrink the KV cache?**

   <details><summary>Answer</summary>

   Every head keeps its own queries, but the heads in a group share one set of keys and one set of values. The KV cache stores keys and values for every key/value head, layer and token, so going from 12 key/value heads to 4 makes it 3 times smaller (and multi-query attention, with a single shared set, 12 times smaller). The queries are not cached, so keeping them separate costs no cache.

   </details>

4. **A 768 × 768 matrix gets a LoRA adapter of rank 4. How many trainable numbers is that?**

   <details><summary>Answer</summary>

   A is 4 × 768 and B is 768 × 4, so 2 × 4 × 768 = 6,144 trainable numbers, against 589,824 frozen ones — about 1% as many.

   </details>

5. **Does retrieval-augmented generation change the model's parameters? What does it change?**

   <details><summary>Answer</summary>

   No. The model stays frozen. RAG changes the input: documents are retrieved (typically by the similarity of embedding vectors) and placed in the prompt, so the model can read information it was never trained on. The cost is context-window space, and the answer can only be as good as what was retrieved.

   </details>

## Exercises

1. In python_demos/ep14_lora_and_quantization.py, change the LoRA rank r from 8 to 2, and then to 32. Count the trainable numbers each time, and watch the final loss. The hidden change in the toy task has rank 4 — which ranks are enough?
2. By hand, quantize the small 3 × 3 matrix from the episode to 2 bits (integers −1, 0, 1). What is the scale, which integers are stored, and what is the largest rounding error? Check with quantize(W_small, 2) in the demo.

## New terms in this episode

| Term | Meaning |
|---|---|
| **Scaling law** | An empirical rule for how a model's loss changes as parameters, data or compute grow. Kaplan et al. (2020) found smooth power laws. |
| **Power law** | A relationship of the form L ∝ N^(−α): multiplying N by a fixed factor always multiplies L by the same factor. |
| **Compute-optimal training** | Choosing model size and amount of training data to get the lowest loss for a fixed compute budget (Hoffmann et al., 2022). |
| **Mixture of Experts (MoE)** | A layer in which the single feed-forward network is replaced by several expert networks and a router that sends each token to a few of them. |
| **Expert** | One of the feed-forward networks inside a mixture-of-experts layer. |
| **Router (gating network)** | A small network, g = softmax(W_r x), that scores the experts for each token. |
| **Top-k routing** | Keeping only the k experts with the highest router probabilities for a token, and rescaling those probabilities to sum to 1. |
| **Sparse activation** | Using only a fraction of a model's parameters for any one token. |
| **Load balancing** | Training the router so that tokens are spread across the experts instead of piling onto a few. |
| **Multi-query attention (MQA)** | Attention in which all heads keep their own queries but share a single set of keys and values. |
| **Grouped-query attention (GQA)** | Attention in which heads are put in groups; each group shares one set of keys and values. Sits between multi-head and multi-query attention. |
| **FlashAttention** | An exact implementation of attention that processes the computation in blocks that fit in fast GPU memory, never storing the full T × T matrix. |
| **Base model** | A pretrained model before any fine-tuning: a next-token predictor. |
| **Fine-tuning** | Continuing to train a pretrained model on a narrower dataset. |
| **Supervised fine-tuning (SFT)** | Fine-tuning on instruction–response examples with the usual next-token cross-entropy loss. |
| **Preference optimization** | Training on pairs of responses in which one is preferred over the other. |
| **Direct Preference Optimization (DPO)** | A preference-optimization method with a single loss that compares the model with a frozen reference model; no reward model and no reinforcement learning (Rafailov et al., 2023). |
| **Reference model (π_ref)** | A frozen copy of the model from before preference training, used to measure and limit how far the trained model drifts. |
| **RLHF** | Reinforcement learning from human feedback: human comparisons train a reward model, and the language model is optimised to produce responses the reward model scores highly. |
| **Reward model** | A network trained to predict human preferences: it reads a prompt and a response and outputs one score. |
| **PPO** | Proximal policy optimization, the reinforcement-learning algorithm classically used in RLHF (Schulman et al., 2017). |
| **Parameter-efficient fine-tuning (PEFT)** | Adapting a model by training only a small number of new parameters while the original ones stay frozen. |
| **LoRA** | Low-rank adaptation: freeze W and learn ΔW = B·A, so the layer uses W′ = W + B·A. |
| **Rank (r)** | In LoRA, the inner dimension of the two thin matrices A (r × d) and B (d × r). |
| **Adapter** | The small set of trained parameters (for LoRA, the matrices A and B) that customises a frozen base model. |
| **Quantization** | Storing weights with fewer bits, for example as 8-bit or 4-bit integers together with a scale factor. |
| **Scale (quantization)** | The number that converts between stored integers and real weights: q = round(w / scale), ŵ = q × scale. |
| **Distillation** | Training a smaller student model to match the output probabilities of a larger teacher model. |
| **Soft targets** | The teacher's full probability distribution, softened with a temperature, used as the training target for the student. |
| **Retrieval-Augmented Generation (RAG)** | Retrieving relevant documents and placing them in the prompt, so a frozen model can use information it was never trained on. |
| **Cosine similarity** | The dot product of two vectors after each is scaled to length 1; used to compare embedding vectors. |

## References

- Kaplan et al. (2020), "Scaling Laws for Neural Language Models", arXiv:2001.08361 — power laws in parameters, data and compute; the exponent ≈ 0.076 for parameters.
- Hoffmann et al. (2022), "Training Compute-Optimal Large Language Models", NeurIPS 2022, arXiv:2203.15556 — "Chinchilla": 70 billion parameters, 1.4 trillion tokens; model size and data should be scaled together.
- Jacobs, Jordan, Nowlan & Hinton (1991), "Adaptive Mixtures of Local Experts", Neural Computation 3(1) — the original mixture of experts.
- Shazeer et al. (2017), "Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer", ICLR 2017, arXiv:1701.06538 — top-k gating.
- Fedus, Zoph & Shazeer (2022), "Switch Transformers", JMLR 23(120), arXiv:2101.03961 — a transformer that routes each token to a single expert.
- Shazeer (2019), "Fast Transformer Decoding: One Write-Head is All You Need", arXiv:1911.02150 — multi-query attention.
- Ainslie et al. (2023), "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints", EMNLP 2023, arXiv:2305.13245 — grouped-query attention.
- Dao et al. (2022), "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness", NeurIPS 2022, arXiv:2205.14135.
- Ouyang et al. (2022), "Training language models to follow instructions with human feedback", NeurIPS 2022, arXiv:2203.02155 — InstructGPT; supervised fine-tuning, a reward model, PPO with a KL penalty.
- Christiano et al. (2017), "Deep Reinforcement Learning from Human Preferences", NeurIPS 2017, arXiv:1706.03741.
- Schulman et al. (2017), "Proximal Policy Optimization Algorithms", arXiv:1707.06347.
- Rafailov et al. (2023), "Direct Preference Optimization: Your Language Model is Secretly a Reward Model", NeurIPS 2023, arXiv:2305.18290.
- Hu et al. (2022), "LoRA: Low-Rank Adaptation of Large Language Models", ICLR 2022, arXiv:2106.09685.
- Houlsby et al. (2019), "Parameter-Efficient Transfer Learning for NLP", ICML 2019, arXiv:1902.00751 — adapters.
- Jacob et al. (2018), "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference", CVPR 2018, arXiv:1712.05877.
- Dettmers et al. (2022), "LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale", NeurIPS 2022, arXiv:2208.07339.
- Hinton, Vinyals & Dean (2015), "Distilling the Knowledge in a Neural Network", arXiv:1503.02531 — soft targets with a temperature.
- Sanh et al. (2019), "DistilBERT, a distilled version of BERT", arXiv:1910.01108 — a published example of the size/quality trade-off.
- Lewis et al. (2020), "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", NeurIPS 2020, arXiv:2005.11401.
- Radford et al. (2019), "Language Models are Unsupervised Multitask Learners" — GPT-2 small, the source of the sizes used for the worked numbers (768, 12 layers, 12 heads, 1,024 tokens).

Full citations: [`references/bibliography.md`](../../references/bibliography.md)

## Code for this episode

- [`code/ep14_lora_and_quantization.py`](code/ep14_lora_and_quantization.py)

## Next episode

**Build a Tiny GPT From Scratch** — A complete character-level GPT in PyTorch, written line by line, trained on real text and made to generate.
