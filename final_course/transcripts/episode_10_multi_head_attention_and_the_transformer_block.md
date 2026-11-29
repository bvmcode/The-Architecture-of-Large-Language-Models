# Episode 10: Multi-Head Attention and the Transformer Block

*Module 3 · From neural networks to transformers*

> Several heads, a mask that hides the future, and the stackable unit every large language model repeats

**Transcript** · Runtime: 17:16

## [0:00] Opening

A large language model is, for the most part, one component repeated again and again: the
transformer block. In this episode, we build that block piece by piece: several attention heads, a
mask that hides the future, and the layers that make a deep stack trainable.

## [0:19] Where we left off

In the last episode, we built attention. Every token compares its query with every key, softmax
turns the scores into weights, and the token takes a weighted sum of the values. All of it fits in
one formula: softmax(QKᵀ / √d_k) V. But we ended with two gaps. Each token gets only one pattern of
attention. And every token can see the tokens that come after it. We close both gaps now, and then
build the rest of the block around attention.

## [0:54] One pattern is not enough

Start with the first gap. Here is a sentence from last time, and in it, the word "it". To make sense
of it, a model needs several things at once. What does it refer to? The animal. What is the action?
Crossing. And what came just before? The word "because". A reference, a piece of grammar, a
position: three different relationships. But one attention gives the token a single row of weights,
and that row must sum to one. So the relationships compete. More weight for one means less for the
others, and everything is blended into a single average. The fix is simple: give the token several
patterns, each free to follow a different relationship.

## [1:37] Multi-head attention

This is multi-head attention. Instead of one attention, we run several, side by side. Each one is
called a head. Think of a team of readers going over the same sentence. Each has one question in
mind, and they all read at the same time. Here are the details, with the numbers of GPT-2 small.
Each token's vector has 768 numbers: that is d_model. And there are 12 heads; we write that number
as h. Every head has its own three matrices: W_Q, W_K and W_V. But they are small: they turn the 768
numbers into queries, keys and values of only 64 numbers. That is 768 divided by 12. So each head
views the token through its own 64-dimensional window. That window is called a representation
subspace. Inside its subspace, each head runs exactly the attention of the last episode: scores,
scaling, softmax, weighted sum. The heads do not talk to each other, so each can learn its own
pattern. In trained models, researchers do find heads with recognisable jobs, such as following the
previous token, or linking a pronoun to its noun. Many others are harder to interpret. Each head
hands back 64 numbers per token. We place the twelve results end to end. That is concatenation, and
it gives 768 numbers again. One last matrix, W_O, the output projection, mixes the twelve results
into a single vector. As a formula: MultiHead(x) = Concat(head₁, …, head_h) · W_O.

## [3:25] Twelve heads for the price of one

Does this cost twelve times as much? No. Let's count the weights. One big head would need a query
matrix of 768 by 768: 589,824 weights. A small head needs only 64 by 768: 49,152 weights. And twelve
of them make exactly the same total. In code, the twelve small matrices are simply stored stacked,
as one large one. Add the keys, the values, the output projection and the biases, and multi-head
attention in GPT-2 small has 2,362,368 parameters: about 2.4 million. The cost of one big head, but
twelve different patterns instead of one.

## [4:10] No looking ahead

Now the second gap. A language model like GPT writes text one token at a time, each new token
computed from the ones before it. Such a model is called autoregressive. Remember how it is trained.
At every position, it must predict the token that comes next. Here, the second "the" has to predict
"mat". But if attention may look to the right, the answer is sitting in plain view. The model would
simply learn to copy it. Its loss would fall to almost nothing, and it would have learned nothing
about language. And when the model is actually used, the later tokens do not exist yet. There is
nothing to the right to look at. So the rule is this. A token may attend to itself and to earlier
tokens, never to later ones. This is called causal attention, because information only flows
forward, from the past to the present.

## [5:06] The causal mask

How do we enforce that? With one small change to the calculation, made just before the softmax. Here
are the scaled scores of our three tokens from last time. Each row is a token doing the looking.
Each column is a token being looked at. Every cell above the diagonal is a token looking at a later
one. We overwrite those three scores with −∞. Why −∞? Because softmax raises e to the power of each
score, and e to the power −∞ is exactly zero. Take the row of "cat". Its scores are now 1.414, 2.828
and −∞. e to those powers gives 4.11, 16.92 and 0. The total is 21.03. Dividing each by the total
gives the weights: 0.196, 0.804, and exactly 0. The row still sums to one. The later token gets
nothing, and the weight is shared among the tokens that are allowed. The first token, "the", can
only see itself, so its whole weight, 1, goes there. And the last token, "sat", sees everything, so
its row is unchanged: one third each. The weights now form a triangle. This pattern of blocked cells
is the causal mask. The outputs follow as before: weights times values. "Cat" leaves attention as
[0.196, 0.804], built only from itself and the token before it. In code, the mask is a single line.
And every head in every block applies it.

## [6:49] Residual connections

Attention is the heart of the block. But to stack dozens of blocks and still train them, we need two
supporting ideas. The first is the residual connection. Normally, a layer replaces its input. x goes
in, and f(x) comes out. With a residual connection, we keep the input and add the layer's result to
it. The output is x + f(x). So the layer no longer rebuilds the whole vector. It only computes a
correction. Here, 2 becomes 2.3, and −1 becomes −0.8. It is like editing a draft, instead of
rewriting the page from scratch. It also rescues the gradients. In episode seven, a gradient sent
back through ten sigmoid layers shrank to about one millionth. That was the vanishing gradient
problem. The addition opens a second route. The slope of x + f(x) with respect to x is 1, plus the
slope of f. That 1 is a clean path, straight past the layer. In a toy stack of twelve sigmoid
layers, adding these connections made the gradient at the first layer billions of times larger. And
it gives us a useful picture. Each token's vector runs straight through the model, like a stream.
Every layer reads from the stream, and adds its correction back in. This is the residual stream.

## [8:16] Layer normalization

The second supporting idea is layer normalization. As vectors pass through many layers, their
numbers can drift: growing very large, or shrinking toward zero. That makes deep networks hard to
train. Layer normalization resets the scale, one token's vector at a time. Take this one: 1, 7, 9,
15. First, find the mean, written μ. Here it is 8. Subtract it from every entry: −7, −1, 1, 7. The
vector is now centred on zero. Second, find the standard deviation, written σ: the typical distance
of the entries from the mean. Here σ is just a number, not the sigmoid function. To get it, square
the four distances, average them, and take the square root. That gives 5. Divide by it: −1.4, −0.2,
0.2, 1.4. Whatever the vector looked like before, it now has mean zero and standard deviation one.
Finally, two learned vectors, γ and β, rescale and shift each entry, so the model can choose the
scale that works best. They start at one and zero, which changes nothing. Altogether: LN(x) = γ · (x
− μ)/σ + β. A vector a hundred times larger comes out exactly the same. That is the point: every
layer receives its input in a stable range, and that lets a deep stack train.

## [9:53] The feed-forward network

Attention lets tokens exchange information. But attention itself is little more than weighted
averaging. Something still has to work on what each token has gathered. That is the job of the feed-
forward network: a small network like the one we built in episode four, with two linear layers and
an activation function between them. FFN(x) = W₂ · GELU(W₁x + b₁) + b₂. The first layer expands the
vector to four times its width: from 768 numbers to 3,072. The second brings it back to 768. The
activation is GELU, the smooth relative of ReLU from episode five. Without it, the two linear layers
would collapse into one. The choice varies. The original transformer of 2017 used ReLU. GPT-2 uses
GELU. And many recent models use a variant called SwiGLU. One detail matters a great deal. The same
network is applied to every position separately. Here, nothing passes from one token to another. So
there is a clean division of labour. Attention moves information between tokens. The feed-forward
network processes each token's vector on its own. And it is the larger of the two: about 4.7 million
parameters in GPT-2 small, twice as many as attention.

## [11:33] The complete transformer block

We now have every piece. Let's assemble the transformer block, starting with the residual stream: a
token's vector, x, flowing through. Step one. A copy of x is normalized, goes through multi-head
attention with its causal mask, and the result is added back to the stream. x = x +
Attention(LN(x)). Step two has the same shape. A copy is normalized again, goes through the feed-
forward network, and is added back. x = x + FFN(LN(x)). That is the entire block: two sublayers,
each wrapped in the same pattern. Normalize, transform, add. Because the normalization comes before
each sublayer, this is called the pre-norm arrangement. GPT-2 uses it, and so do most modern models.
The original transformer of 2017 normalized after the addition instead: LN(x + f(x)). That is post-
norm. Pre-norm leaves the residual stream itself untouched, and deep stacks tend to train more
stably that way. In code, the whole block is two lines.

## [12:49] Following the shapes

Let's follow a batch of data through the block and watch the shapes. From here on, we write tensors
the way PyTorch stores them. The input has three dimensions: (B, T, d_model). B is the batch size:
how many sequences we process at once. T is the sequence length: the number of tokens in each. And
d_model is the width of every token's vector: 768. Inside attention, the queries, keys and values
are split into heads: (B, 12, T, 64). Twelve heads, each with 64 numbers per token. The attention
scores have shape (B, 12, T, T): for every sequence and every head, one score for each pair of
tokens. This is where the mask and the softmax act. Multiplying by the values gives the head
outputs: (B, 12, T, 64). Concatenating the heads restores (B, T, 768), and the output projection
keeps that shape. Then the feed-forward network widens every vector: (B, T, 3072). And narrows it
again: (B, T, 768). Same shape in, same shape out. The layer norms and the additions never change a
shape either. And that is exactly what lets us stack blocks.

## [14:10] Stacking blocks

Because the output has the same shape as the input, the output of one block can be the input of the
next. GPT-2 small stacks 12 blocks. Large models stack dozens, and some more than a hundred. The
blocks share one design, but not their weights. Each block has its own parameters, and learns its
own job. How many? In GPT-2 small, one block has about 2.4 million parameters in attention, 4.7
million in the feed-forward network, and just 3,072 in its two layer norms. Together, about 7.1
million per block, and 85 million for all twelve: roughly two thirds of the entire model. And
through all of them runs the residual stream. Every block reads from it, and adds a little more to
it.

## [15:02] Recap

Let's recap, with five key takeaways. One. Multi-head attention runs several attentions in parallel,
each in its own subspace, then concatenates and projects. Two. The causal mask sets scores for later
tokens to −∞, so no token can see the future. Three. A residual connection, x + f(x), gives
information and gradients a clean path. Four. Layer normalization rescales each token's vector to
mean 0 and standard deviation 1. Five. A block is x = x + Attention(LN(x)), then x = x + FFN(LN(x));
the shape is unchanged, so blocks stack.

## [15:47] Review questions

Here are five questions to check your understanding. Pause the video and try to answer each one out
loud. Why can twelve small heads capture more than one big head, and why do they cost about the
same? Why must an autoregressive language model not attend to later tokens — in training, and in
generation? A token's masked scores are 1.414, 2.828 and −∞. What are its attention weights, and why
do they still sum to one? What does a residual connection contribute to a deep stack, and what does
layer normalization contribute? In GPT-2 small, what are the shapes of a block's input, its
attention scores, and its feed-forward hidden layer?

## [16:35] Exercises

And two exercises. First: by hand, apply layer normalization to the vector [2, 4, 4, 10]. Find the
mean, the standard deviation, and the four normalized entries. Second: in this episode's demo code,
change the number of heads from twelve to six. Before you run it, predict the new shape of the
attention scores, and the new parameter count.

## [17:01] Next episode

In the next episode, we put the block to work: embeddings at the bottom, a stack of blocks in the
middle, and a projection onto the vocabulary at the top. The complete decoder-only transformer. I'll
see you there.

