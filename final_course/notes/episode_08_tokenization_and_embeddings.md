# Episode 8: Tokenization and Embeddings

*Module 3 · From neural networks to transformers*

> How text becomes the numbers a neural network can compute with

## Learning objectives

- Explain why text must be converted to numbers, and the two steps that do it: tokenization and embedding.
- Compare character, word and subword tokenization, and say why subwords are the middle path.
- Run Byte Pair Encoding by hand on a tiny corpus: count pairs, merge the most frequent, repeat; and use the list of merges to tokenize a new word.
- Read real GPT-2 tokenizations: token IDs, leading spaces, split words, numbers and punctuation, and explain the vocabulary-size trade-off.
- Describe the embedding matrix E of shape (vocabulary size × d_model), and show that looking up a row equals multiplying a one-hot vector by E.
- Count the parameters in GPT-2 small's embedding tables and state the shape of an embedded sequence.
- Explain why trained embeddings place related tokens close together, how cosine similarity measures that, and the limits of the king − man + woman ≈ queen observation.
- Explain why positional information is needed and how learned and sinusoidal position encodings supply it.

## Five key takeaways

1. Tokenization turns text into integers: the text is cut into tokens from a fixed vocabulary, and each token is replaced by its ID.
2. Byte pair encoding builds the vocabulary by repeatedly merging the most frequent pair of neighbouring symbols; the ordered list of merges is the tokenizer.
3. The embedding matrix holds one learned row per token; looking up a row is the same as multiplying a one-hot vector by the matrix.
4. Training pulls tokens used in similar contexts toward each other, so distance and direction in embedding space carry meaning.
5. Positional information is added to every token vector, giving a matrix of shape sequence length by d_model that enters the transformer.

## Review questions

1. **Why do language models use subword tokens rather than single characters or whole words?**

   <details><summary>Answer</summary>

   Characters give a tiny vocabulary but very long sequences of units that carry little meaning. Whole words give short sequences but an enormous, never-complete vocabulary in which unseen words become 'unknown' and related words share nothing. Subword tokens keep common words whole and build rare words from reusable pieces, so the vocabulary stays a manageable size and any text can be represented.

   </details>

2. **In byte pair encoding, what happens in one merge step?**

   <details><summary>Answer</summary>

   Every pair of neighbouring symbols in the corpus is counted (weighted by word frequency); the most frequent pair is merged into a single new symbol everywhere it occurs; and that new symbol is added to the vocabulary. The merge is appended to an ordered list, and that list is the tokenizer.

   </details>

3. **What is the shape of GPT-2 small's token embedding matrix, and what does one row hold?**

   <details><summary>Answer</summary>

   50,257 × 768: one row for each token in the vocabulary and d_model = 768 columns, 38,597,376 learned numbers in total (about 31% of the model's parameters). Row i is the vector — the embedding — of the token whose ID is i.

   </details>

4. **Why is an embedding lookup the same as multiplying by a one-hot vector?**

   <details><summary>Answer</summary>

   A one-hot vector is all zeros except for a single 1 at the token's ID. Multiplying it by E adds up the rows of E weighted by those entries: every row is multiplied by 0 except the row at the token's ID, which is multiplied by 1. The result is exactly that row, E[id].

   </details>

5. **What goes wrong if positional information is left out?**

   <details><summary>Answer</summary>

   The embedded sentence is just a collection of token vectors, and attention by itself has no sense of order, so 'the dog bites the man' and 'the man bites the dog' would be the same set of vectors. Adding a position-dependent vector to each token embedding makes the same token at different positions produce different vectors, so order is available to the model.

   </details>

## Exercises

1. By hand, using the six merges learned in this episode (e+s, es+t, l+o, lo+w, n+e, ne+w), tokenize the words "newest", "slow" and "wider". Then run python_demos/ep08_tokenization_and_embeddings.py and check your answers with encode_bpe.
2. In the same demo, use the real GPT-2 tokenizer on your own name and on one long, unusual word. How many tokens does each become? Add or remove a leading space and watch the token IDs change.

## New terms in this episode

| Term | Meaning |
|---|---|
| **Tokenization** | Converting text into a sequence of tokens, and each token into its integer ID. |
| **Tokenizer** | The fixed procedure (for BPE: a vocabulary plus an ordered list of merges) that performs tokenization; it is built once, before the model is trained. |
| **Subword tokenization** | Tokenization in which common words are single tokens and rarer words are split into smaller, reusable pieces. |
| **Byte Pair Encoding (BPE)** | An algorithm that builds a subword vocabulary by starting from single characters (or bytes) and repeatedly merging the most frequent pair of neighbouring symbols into a new symbol. |
| **Merge** | One step of BPE training: a pair of symbols that becomes a new vocabulary entry. Replaying the merges in order tokenizes new text. |
| **Vocabulary size** | The number of distinct tokens a model knows; 50,257 for GPT-2, roughly 30,000 to 260,000 for other models. |
| **One-hot vector** | A vector that is all zeros except for a single 1; here, with the 1 at the position given by a token ID. |
| **Embedding matrix (E)** | A learned table of shape (vocabulary size × d_model); row i is the vector for the token with ID i. |
| **Token embedding** | The row of the embedding matrix selected by a token's ID: the vector that represents that token. |
| **Embedding dimension (d_model)** | The length of each token's vector, and the width of the data flowing through a transformer; 768 in GPT-2 small. |
| **Embedding space** | The d_model-dimensional space in which every token's vector is a point; after training, related tokens lie near each other. |
| **Cosine similarity** | The dot product of two vectors divided by the product of their lengths: 1 for the same direction, 0 for unrelated (perpendicular), −1 for opposite. |
| **Context-free embedding** | An embedding that is the same wherever the token appears; the input embeddings of an LLM are context-free, and attention makes them context-dependent. |
| **Position embedding** | A vector that encodes where in the sequence a token sits; in GPT-2 it is a row of a second learned table and is added to the token embedding. |
| **Sinusoidal positional encoding** | The fixed, formula-based position vectors of the original transformer, built from sines and cosines of different wavelengths. |

## References

- Sennrich, Haddow & Birch (2016), "Neural Machine Translation of Rare Words with Subword Units" — byte pair encoding for subword tokenization; source of the low / lower / newest / widest example.
- Gage (1994), "A New Algorithm for Data Compression" — the original byte pair encoding.
- Radford et al. (2019), "Language Models are Unsupervised Multitask Learners" — GPT-2: byte-level BPE with a 50,257-token vocabulary, learned position embeddings, 1,024-token context.
- Mikolov, Yih & Zweig (2013), "Linguistic Regularities in Continuous Space Word Representations" — the king − man + woman ≈ queen observation.
- Mikolov, Chen, Corrado & Dean (2013), "Efficient Estimation of Word Representations in Vector Space" — word2vec.
- Vaswani et al. (2017), "Attention Is All You Need" — the transformer and its sinusoidal positional encoding.
- Su et al. (2021), "RoFormer: Enhanced Transformer with Rotary Position Embedding" — RoPE (covered in Episode 11).
- PyTorch documentation — torch.nn.Embedding.

Full citations: [`references/bibliography.md`](../../references/bibliography.md)

## Code for this episode

- [`code/ep08_tokenization_and_embeddings.py`](code/ep08_tokenization_and_embeddings.py)

## Next episode

**Attention: The Breakthrough Idea** — How each token asks a question of every other token, and how the answers reshape its vector, so that "bank" finally knows which bank it is.
