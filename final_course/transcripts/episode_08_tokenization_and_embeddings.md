# Episode 8: Tokenization and Embeddings

*Module 3 · From neural networks to transformers*

> How text becomes the numbers a neural network can compute with

**Transcript** · Runtime: 15:09

## [0:00] Opening

A neural network can only do arithmetic: it multiplies numbers, and adds them. But language does not
arrive as numbers. It arrives as text. In this episode we build the bridge. Tokenization turns text
into integers, and embeddings turn those integers into vectors that a network can work with.

## [0:21] Previously

In the last five episodes we built a neural network from the ground up. Numbers flow forward through
layers of weights, and out comes a prediction. A loss measures the error. Backpropagation sends
gradients backward, and gradient descent nudges every weight a little way downhill. That recipe is
completely general. But every input so far was already a number. From now on, the input is language.

## [0:49] Text is not numbers

Here is the difficulty. A layer computes a weighted sum, z = Wx + b. So what is W times the word
"cat"? It is simply not defined. Before any layer can run, text has to become numbers. And not just
any numbers: numbers the network can learn from. This takes two steps. Tokenization cuts the text
into pieces, and gives each piece an integer. Embedding then swaps each integer for a vector. Let's
take them in order, starting with a simple question. What should the pieces be?

## [1:25] Characters, words, or something between

One option is single characters. The vocabulary is tiny: about a hundred symbols cover everyday
English. But our short sentence becomes twenty-two units, and a single letter carries almost no
meaning. The network would have to assemble every word by itself. The opposite option is whole
words. Now each unit means something, and the sequence is short. But the vocabulary explodes:
hundreds of thousands of words, plus names, numbers and typos. And any word missing from the list
turns into a useless "unknown" symbol. Related words share nothing, either. "Run", "runs" and
"running" are just three separate entries. Modern models take a middle path, called subword
tokenization. Common words stay whole. Rare words are assembled from smaller, reusable pieces.

## [2:18] Byte Pair Encoding: learning the pieces

Which pieces, though? The most widely used recipe is called byte pair encoding, or BPE. It learns
the pieces from data, simply by counting. Here is a tiny corpus: four words, and how often each
occurs. We begin by splitting every word into single characters. The vocabulary is just these ten
letters. Step one: count every pair of neighbours. The pair "e", "s" occurs in "newest", six times,
and in "widest", three times. Nine in total. No pair is more frequent. So we merge it, everywhere,
into one new token: "es". The vocabulary grows to eleven. Then we repeat. Count again: now "es"
followed by "t" leads, with nine. Merge. We have a token "est". Again: "l" and "o", seven times.
Then "lo" and "w". After four merges, the word "low" is a single token. Two more merges build "new".
Frequent chunks have become tokens, purely from statistics. Nobody told the algorithm what a word
ending is.

## [3:24] The merge list is the tokenizer

We stop when the vocabulary reaches the size we want. And here is the key point: the ordered list of
merges is the tokenizer. It is built once, before the model is trained, and then it never changes.
To tokenize new text, split it into characters and replay the merges in order. Take "lowest": a word
that never appeared in our corpus. "e", "s" merge. Then "es", "t". Then "l", "o", and "lo", "w". Two
tokens: "low" and "est". A word never seen before, built from familiar parts. GPT-2 uses this same
procedure, with one twist: it starts from bytes instead of letters. 256 byte values, plus 50,000
learned merges, plus one special end-of-text token. That makes 50,257 tokens. And since any text at
all is a sequence of bytes, nothing is ever unknown: every language, every emoji, every typo can be
encoded.

## [4:28] Real sentences, real tokens

Here is the real GPT-2 tokenizer at work. Our course sentence becomes six tokens. Each has a token
ID: its row number in the vocabulary. Look at the dots: a leading space is part of the token. So
"cat" with a space, and "cat" without, are different tokens with different IDs. Longer or rarer
words are split. "Tokenization" becomes "Token" and "ization". But do not expect grammar.
"Unhappiness" comes out as "un", "h", and "appiness". The cuts follow statistics, not meaning.
Punctuation marks are tokens too, and long numbers are chopped into groups of digits. A handy rule
of thumb for English: one token is about three quarters of a word.

## [5:14] Vocabulary size is a trade-off

The number of entries in the vocabulary is the vocabulary size. For GPT-2 it is 50,257. Modern
models range from about thirty thousand to roughly a quarter of a million. It is a design choice,
and a trade-off. A small vocabulary means short pieces, so every text becomes a long sequence, and
long sequences are expensive to process. A large vocabulary gives short sequences, but a bigger
table to store, and many rare tokens that the model seldom sees in training.

## [5:51] The embedding matrix

Tokenization gave us integers. But a token ID is only a label. The fact that one ID is bigger than
another means nothing, so we must not do arithmetic on the IDs themselves. Instead, the model keeps
a table with one row for every token in its vocabulary. It is called the embedding matrix, written
E. Here is a toy version: six tokens, three numbers per row. To embed the token "cat", ID 1, we just
take row 1. That row is the token's vector: its embedding. Mathematically, this lookup is a matrix
multiplication. Write the ID as a one-hot vector: all zeros, with a single 1 in position 1. Multiply
it by E. Every row is multiplied by zero, except row 1, which is multiplied by one. The result is
exactly that row. So an embedding layer is an ordinary linear layer in disguise. In code, we skip
the multiplication and simply index the row.

## [6:56] Real sizes: d_model and the parameter count

The number of columns is the embedding dimension, written d_model: the length of every token's
vector. Our toy uses 3. GPT-2 small uses 768, and the largest models use several thousand. So the
real table has 50,257 rows and 768 columns: about 38.6 million numbers. That is 31 percent of all
the parameters in GPT-2 small. Feed in our six token IDs, and six rows come out. The sentence is now
a matrix of shape 6 by 768: sequence length by d_model. In PyTorch this is one layer, nn.Embedding.
Hand it the IDs, and it returns the rows.

## [7:46] The table is learned

Where do the numbers in the table come from? They are parameters, just like the weights of any
layer. They start out random. During training, the loss sends gradients backward through the whole
network, right down into the rows that were looked up. Gradient descent then adjusts those rows. Now
think of two tokens that appear in similar contexts, like "cat" and "dog". Both are surrounded by
the same kinds of words. To predict those surroundings, the model needs much the same information
from each. So they receive similar updates, and their vectors drift toward each other.

## [8:24] Embedding space

The result is a kind of map. Each token's vector is a point in a space with hundreds of dimensions.
We cannot draw that, so here is a sketch in two dimensions. It is an illustration, not real model
data. Tokens with related meanings end up in the same neighbourhood: animals here, cities there,
actions over here. To measure closeness we use the dot product from episode two, usually in a
normalized form called cosine similarity: the dot product divided by the lengths of the two vectors.
It is 1 when two vectors point the same way, near 0 when they are unrelated, and negative when they
point apart. In our toy table, "cat" and "dog" score 0.99; "cat" and "on", −0.54.

## [9:13] Directions carry meaning — with limits

Directions in this space can carry meaning too. In 2013, researchers studying word vectors from a
model called word2vec noticed something striking. Take the vector for "king". Subtract "man". Add
"woman". The nearest vector to the result is "queen". Treat this famous result with care. It is an
approximate regularity. The well-known examples are hand-picked, and many other analogies fail.
Embeddings also absorb whatever patterns are in their training text, including its social biases.
One more limit. These input embeddings are context-free. "Bank" gets exactly the same vector beside
a river and inside a bank account. Fixing that is the job of attention, in the next episode.

## [10:02] Where is each token? Positions

There is still a hole in our scheme. Compare these two sentences. Same tokens, different order,
opposite meaning. After embedding, both are the same collection of vectors. And the attention
mechanism we are about to meet has, by itself, no sense of order: it treats its input as a set. So
we write each token's position into its vector. GPT-2 does this with a second learned table: one row
per position, 1,024 rows of 768 numbers. The two rows are simply added: x = token embedding +
position embedding. For "cat" at position 1, that gives 1.0, 0.1, −0.2. Now the same token in two
different positions produces two different vectors. Word order is back in the data. It also sets a
hard limit: with 1,024 rows in that table, GPT-2 cannot read more than 1,024 tokens at once.

## [11:06] Sinusoidal positions, and a preview of RoPE

The original transformer, in 2017, used a fixed formula instead of a learned table: the sinusoidal
positional encoding. "pos" is the token's position: 0, 1, 2, and so on. "i" counts pairs of
dimensions. And d_model is the length of the vector, as before. Each pair of dimensions holds the
sine and the cosine of one angle. Dividing by a power of ten thousand makes that angle turn quickly
in the first pairs, and very slowly in the last. For example, with a d_model of 4, position 1
becomes these four numbers. As a heatmap, with one column per position, it looks like this. The top
rows flicker quickly. The bottom rows change slowly, like the hands of a clock. Every position gets
its own unique pattern, which is added to the token embedding exactly as before. Nothing here is
learned, so there is no table to run out of. Most recent models use a third method, rotary position
embeddings, or RoPE, which rotates vectors inside the attention step. We will meet it in episode
eleven.

## [12:18] Where we stand

Let's take stock. Text went in. The tokenizer cut it into tokens, and looked up their IDs. The
embedding matrix turned each ID into a vector that says what the token is. Positional information
added where it is. The result is a matrix with one row per token: sequence length by d_model. This
is what enters the first transformer layer. But notice what is missing. Each vector was built from
one token alone. It knows nothing about its neighbours. Letting tokens exchange information is the
breakthrough idea we turn to next.

## [12:56] Recap

Let's recap, with five key takeaways. One. Tokenization turns text into integers: the text is cut
into tokens from a fixed vocabulary, and each token is replaced by its ID. Two. Byte pair encoding
builds the vocabulary by repeatedly merging the most frequent pair of neighbouring symbols. The
ordered list of merges is the tokenizer. Three. The embedding matrix holds one learned row per
token. Looking up a row is the same as multiplying a one-hot vector by the matrix. Four. Training
pulls tokens used in similar contexts toward each other, so distance and direction in embedding
space carry meaning. Five. Positional information is added to every token vector, giving a matrix of
shape sequence length by d_model that enters the transformer.

## [13:50] Review questions

Here are five questions to check your understanding. Pause the video and try to answer each one out
loud. Why do language models use subword tokens rather than single characters or whole words? In
byte pair encoding, what happens in one merge step? What is the shape of GPT-2 small's token
embedding matrix, and what does one row hold? Why is an embedding lookup the same as multiplying by
a one-hot vector? And what goes wrong if positional information is left out?

## [14:25] Exercises

And two exercises. First: by hand, using the six merges we learned in this episode, tokenize the
words "newest", "slow" and "wider". Then check your answers with the demo code. Second: run the real
GPT-2 tokenizer on your own name, and on one long, unusual word. Add or remove a leading space, and
watch the token IDs change.

## [14:52] Next episode

In the next episode: attention, the breakthrough idea. We will see how each token asks a question of
every other token, and how the answers reshape its vector, so that "bank" finally knows which bank
it is. I'll see you there.

