# Episode 11: Inside a Modern Decoder-Only Transformer

*Module 3 · From neural networks to transformers*

> From token IDs to next-token probabilities — and what today's models change

**Transcript** · Runtime: 17:40

## [0:00] Opening

Over the last three episodes, we built the parts: embeddings, attention, and the transformer block.
Now we assemble them into one complete machine. We will follow a sentence through a GPT-style model,
from token IDs to a probability for every possible next token, and then see what modern models
change.

## [0:22] Where we left off

In the last episode, we assembled the transformer block. Multi-head attention, with a causal mask,
so that no token can look ahead. A feed-forward network, applied to each position separately. And
around both, residual connections and layer normalization. In symbols: x = x + Attn(LN(x)), and then
x = x + FFN(LN(x)). A tensor of shape (B, T, 768) goes in, and the same shape comes out. In GPT-2
small, one block holds about 7.1 million parameters. Because the shape never changes, blocks can be
stacked. Today we add what goes underneath the stack, and what sits on top.

## [1:12] Encoder, decoder, or both?

First, a word about the name. The original transformer of 2017 was built for translation, and it had
two halves. An encoder read the sentence to be translated. Its attention had no mask: every token
could see every other. A decoder wrote the translation, one token at a time, with causal attention
over what it had written so far. A second attention let it look across at the encoder's output. GPT-
style models keep only the decoder-style stack. With no encoder, that second attention disappears
too. What remains is one stack of blocks with causal self-attention. The prompt and its continuation
are a single sequence, read left to right. This is a decoder-only transformer: the design of the GPT
family, and of most generative language models since. For contrast, encoder-only models such as BERT
keep the other half. They see in both directions, which suits understanding a text rather than
writing one.

## [2:17] The data path: into the model

Let's follow our sentence through a complete decoder-only model, using the sizes of GPT-2 small. We
build the diagram from the bottom up. The tokenizer has turned "The cat sat on the" into five
tokens, and each token into an integer ID. Step one: token embeddings. Each ID selects one row of
the embedding matrix, E: a vector of 768 numbers. Five tokens give five rows. The data is now a
matrix of shape 5 × 768: T, the number of tokens, by d_model. Step two: positional information.
GPT-2 has a second learned table, P, with one row per position. Row zero is added to the first
token, row one to the second, and so on. x = E[id] + P[pos]. Still 5 × 768, but every row now says
what its token is, and where it stands.

## [3:18] The data path: through the blocks

Step three: the stack of transformer blocks. GPT-2 small has twelve. In general, the number of
blocks is called N. Inside each block, two things happen. First, causal self-attention: every token
gathers information from itself and from the tokens before it. This is the only place in the whole
model where information passes from one position to another. Second, the feed-forward network
transforms each row on its own. Here, nothing crosses between positions. Neither result replaces the
row. Each is added to it, through the residual connection. So a token's vector travels straight up
the stack, and every block writes a little more into it. After twelve blocks, the shape is still 5 ×
768. But each row now describes its token in the light of everything before it.

## [4:13] The data path: back to words

Now the part we have not yet seen: getting from vectors back to words. Step four: output
normalization. One final layer norm rescales every row, so that the last step receives numbers on a
steady scale. Step five: the vocabulary projection, also called the language-modelling head, or the
unembedding. It is one linear layer: a matrix, W, with a row for every token in the vocabulary.
50,257 rows, each 768 numbers long. Take the final vector of one position, and form its dot product
with every row. Each result is one logit: the raw score of one token. For all positions at once:
logits = h Wᵀ. Here h holds the five final vectors. 5 × 768, times 768 × 50,257, gives 5 × 50,257.
Step six: softmax, from episode five, turns each row of logits into probabilities: all positive, and
adding up to one. Step seven: to predict the next token, read the last row. In our illustrative
example, " mat" gets 0.638, " floor" 0.212, and so on. Those probabilities are made up for
illustration. The path is not: IDs, embeddings, positions, blocks, final norm, projection, softmax.

## [5:46] One prediction per position

We read only the last row. But the model produced five rows of probabilities, not one. Every
position predicts its own next token. The first row is a guess at what follows "The". The second, at
what follows "The cat". The causal mask keeps this honest: each row was computed from its own token
and the earlier ones, never from later ones. When we generate text, the first four rows are simply
ignored. But during training, every row is compared with the token that actually came next. One
sentence, five lessons. That is the subject of the next episode.

## [6:26] Weight tying

One more detail. The output matrix, W, has one row of 768 numbers for every token: exactly the shape
of the embedding matrix, E, at the bottom. GPT-2 does not learn two matrices. It uses E a second
time, as the output projection. This is called weight tying. It is a natural fit. A token's logit
becomes the dot product of the final vector with that token's own embedding: a score for how well
the two match. And it saves 38.6 million parameters. Many models tie these weights; others learn a
separate output matrix.

## [7:07] Telling the model about order

Now back to step two, positional information. This is where recent models differ most from GPT-2. We
have met two methods. GPT-2 learns a table with one vector per position. The 2017 transformer
computed its position vectors from sines and cosines. Both are absolute: they encode position 3, or
position 500, as such. And both are added to the embeddings once, at the bottom of the stack. But
consider language. In "the black cat", what matters is that "black" stands one place before "cat" —
not whether that happens at position 2 or position 502. What attention usually needs is relative
position: how far apart two tokens are. With absolute positions, nothing tells the model that these
two cases are alike. It has to learn that from data. And a learned table simply ends. GPT-2 has rows
for positions 0 to 1,023, and none beyond.

## [8:12] RoPE: position as rotation

Rotary position embeddings, or RoPE, take a different route. Nothing is added to the embeddings at
all. Instead, position enters inside attention, at the moment a query is compared with a key. Here
is the idea in two dimensions. A query vector is an arrow. A key vector is another arrow. Before
comparing them, we rotate each arrow by an angle proportional to its token's position: the position,
times a fixed step, θ. In this picture, θ is 30 degrees. The query is at position 3, so it turns 90
degrees. The key is at position 1, so it turns 30. Recall from episode two: for arrows of fixed
length, the dot product depends only on the angle between them. Here, the score is 4.598. Now slide
both tokens four places along the sentence. Both arrows turn by the same extra angle. The angle
between them is unchanged, and so is the score. Move only the key, one place further back, and the
angle between them changes. The score drops to 3.

## [9:23] RoPE in symbols

Now in symbols. Write R(α) for the rotation of a two-dimensional vector by the angle α. It is a 2 ×
2 matrix of cosines and sines. The query, at position m, becomes R(mθ) q. The key, at position n,
becomes R(nθ) k. And their dot product equals q · R((n − m)θ) k. Why? Turn both arrows back by the
query's angle. A shared rotation cannot change a dot product. The query is back where it started,
and the key is left turned by the difference. So the two positions appear only through their
difference, n − m. The score depends on how far apart the tokens are, not on where they are. The
demo confirms it. Query at 3, key at 1: 4.598. Query at 7, key at 5: the same. Query at 1,000, key
at 998: the same again.

## [10:25] RoPE at full size

A real query has more than two numbers. In a GPT-2-sized head, it has 64. RoPE groups them into 32
pairs, and rotates each pair as its own small arrow. Each pair turns at its own speed: θ_i =
10000^(−2i/d). Here i numbers the pairs, starting from zero, and d is the length of the vector. The
first pair turns one radian, about 57 degrees, per position. The last needs about 47,000 positions
for a single turn. Like the hands of a clock: the fast pairs tell neighbouring tokens apart, the
slow ones tell distant tokens apart. It is the same family of frequencies as the sinusoidal encoding
of episode eight. RoPE is applied to the queries and keys, in every layer. The values are left
alone. And there is nothing to learn: it adds no parameters. It was introduced by Su and colleagues
in 2021, and many recent open models use it.

## [11:32] Foundation and choices

This brings us to an important distinction. Some parts of the design are foundational. Others are
choices, and they differ from one model family to the next. Foundational: token embeddings. Stacked
blocks of self-attention and feed-forward layers, with residual connections and normalization.
Causal masking. And a projection to vocabulary logits, followed by softmax. That skeleton is shared
by every model in this family. Around it sit the choices. Where the normalization goes: after each
sublayer, as in 2017, or before it, as in GPT-2 and most models since. Which normalization: layer
norm, or the simpler RMSNorm, which skips subtracting the mean, and only divides by the root mean
square. The activation in the feed-forward network: ReLU, GELU, or a gated variant called SwiGLU.
The position method: sinusoidal, learned, RoPE, and others. And more. Attention variants such as
grouped-query attention, which we meet in episode fourteen. Bias terms, or none. Tied or separate
output weights. And, of course, the sizes: depth, width, number of heads, and context length.

## [12:50] Two recipes, side by side

Here are two documented recipes. GPT-2, from 2019. And LLaMA, from 2023, whose design many open
models have followed. Both are pre-norm, decoder-only stacks. But LLaMA replaces layer norm with
RMSNorm, GELU with SwiGLU, and the learned position table with RoPE inside attention. It drops the
bias terms. And it is bigger: its smallest version has 32 layers, each 4,096 wide. But look at how
much is the same. The data path we traced is identical in both. One caution. Many commercial models
do not publish their architectures. So we can only describe designs that are documented.

## [13:37] Counting GPT-2 small

Finally, let's count. GPT-2 small is known as a 124-million-parameter model. Where do they all come
from? Token embeddings: 50,257 rows of 768 numbers. That is 38.6 million. Position embeddings: 1,024
rows of 768. About 0.8 million. Twelve blocks, of 7,087,872 parameters each, as we counted last
time: 85 million. The final layer norm: a scale and a shift for each of the 768 dimensions. 1,536.
And the output projection? It is tied to the embedding matrix, so it adds nothing. The total:
124,439,808. Now sort them by kind. The feed-forward layers hold almost half. The embedding table,
nearly a third. Attention, the famous part, less than a quarter. Position embeddings and all 25
layer norms together make up less than one percent.

## [14:50] The model in code

Here is that model as code, from this episode's demo. The constructor lists the components we just
counted: two embedding tables, the blocks, the final norm, and the tied head. The forward method is
the data path: look up, add positions, run the blocks, normalize, project. Run on our five token
IDs, it prints the shape at every stage. The leading one is the batch size: a single sequence. These
weights are random, so its predictions mean nothing yet. But the parameter count matches our total
exactly. Turning random weights into useful ones is the job of training.

## [15:30] Recap

Let's recap, with five key takeaways. One. A decoder-only transformer is one stack of blocks with
causal self-attention. GPT-style models are built this way. Two. The data path: token IDs,
embeddings plus positions, N blocks, a final norm, a projection to vocabulary logits, softmax.
Three. Every position predicts its own next token. To generate, we read the last row. Four. RoPE
rotates queries and keys by position, so attention scores depend on relative distance. Five. The
skeleton is shared. Norms, activations, position methods and sizes vary between model families.

## [16:15] Review questions

Here are five questions to check your understanding. Pause the video and try to answer each one out
loud. What did GPT-style models keep from the 2017 transformer, and what did they drop? For a
sequence of T tokens, what is the shape of the logits, and which row is used to generate the next
token? What is weight tying, and how many parameters does it save in GPT-2 small? Why does a RoPE
attention score depend only on the distance between two tokens? And: name three things that differ
between GPT-2 and a LLaMA-style model, and three that are the same.

## [16:56] Exercises

And two exercises. First: by hand, take the 2-D example, q = (2, 1) and k = (1, 2). For a key three
positions behind the query, rotate k by −90 degrees and compute the dot product. Do you get 3?
Second: predict, then check with the demo. How many parameters would GPT-2 small have without weight
tying? And with 24 blocks instead of 12?

## [17:24] Next episode

Our model is complete, but its weights are random. In the next episode, we train it: shifted
targets, a loss at every position, backpropagation through the whole stack, and the AdamW update.
I'll see you there.

