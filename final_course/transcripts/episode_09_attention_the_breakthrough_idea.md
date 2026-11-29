# Episode 9: Attention: The Breakthrough Idea

*Module 3 · From neural networks to transformers*

> How every token learns to look at the others — and why that changes everything

**Transcript** · Runtime: 17:06

## [0:00] Opening

The word "bank" can mean the side of a river, or the place that keeps your money. You know which one
is meant the moment you see the words around it. In this episode, we give a neural network that same
ability. The mechanism is called attention, and it is the central idea of the transformer.

## [0:19] Where we left off

In the last episode, we turned text into numbers. A sentence became tokens, and each token became a
vector: a row of the embedding matrix, d_model numbers long. We also added information about each
token's position. But we ended on a problem. Every vector was looked up on its own. It knows nothing
about its neighbours. So a token like "bank" starts with exactly the same embedding in every
sentence, whatever words surround it.

## [0:50] Meaning depends on context

Why is that a problem? Because the meaning of a word depends on the words around it. Take "bank". In
"the river bank was muddy", it is the edge of a river. In "the bank approved the loan", it is a
company. Same token, same ID, same embedding. Two different meanings. Here is a subtler case. The
animal didn't cross the street because it was too tired. What does "it" refer to? The animal.
Animals get tired; streets do not. Now change one word: because it was too wide. Now "it" is the
street. The word "it" did not change. Its meaning was decided by another word, several positions
away.

## [1:31] One token at a time is not enough

Could the networks we have built so far sort this out? Suppose we take a network like the one from
episode four, and apply it to each token's vector separately. The vector for "it" goes in, and a new
vector comes out. But the network sees only that one vector. And a network is a function: the same
input always gives the same output. Change "tired" to "wide", and the output for "it" is exactly
what it was. No amount of training can fix this. The information the network needs is simply not in
its input. To resolve the meaning, information has to move between positions. The tokens need a way
to communicate.

## [2:13] The idea of attention

That is exactly what attention provides. Here is the idea in plain words. Every token gets to look
at all the tokens in the sequence, including itself. It decides how relevant each one is, and
expresses that as a weight: a number between zero and one. Then it pulls in information from all of
them, blended according to those weights: a lot from the relevant tokens, almost nothing from the
rest. The result is a new vector for that token: its own meaning, enriched by its context. Because
the tokens of one sequence attend to each other, this is called self-attention. But how does a token
decide what is relevant?

## [2:56] A soft lookup

A helpful analogy is looking something up in a library. You arrive with a question. That is your
query. Every book carries a label describing what it is about: its key. And inside is the content:
its value. In an ordinary lookup, you compare your query with every key, pick the single best match,
and take that one book. Attention is a soft lookup. Every key gets a score for how well it matches
the query. And instead of one book, you take away a weighted mixture of all of them: sixty percent
of this one, thirty percent of that one, a little of the rest. Query, key, and value. Those three
words are the whole vocabulary of attention.

## [3:40] Query, key and value vectors

In a transformer, every token plays all three roles. So every token gets three new vectors. A query
vector, q: what this token is looking for. A key vector, k: what this token offers. It is the label
by which other tokens find it. And a value vector, v: the information it hands over when another
token attends to it. Where do they come from? Each is computed from the token's own vector, x, by
multiplying it by a matrix of weights. q = W_Q x.  k = W_K x.  v = W_V x. This is just the Wx of
episode four, three times over. The three matrices are learnable parameters, shown in amber, and
they are trained by backpropagation like every other weight. Queries and keys share one size, called
d_k, because they are about to be compared with each other. The same three matrices serve every
token. And nobody tells them what to look for. They learn it.

## [4:46] Step 1 · Score every pair

Let's make this concrete with three tokens: the, cat, sat. To keep the arithmetic easy, every query,
key and value has just two numbers. Here are the three queries, one row per token, stacked into a
matrix called Q. And the three keys, stacked the same way into K. These numbers are hand-picked, so
we can calculate in our heads. Real ones are learned, and have dozens to hundreds of dimensions. How
well does a query match a key? We measure it with the dot product from episode two: multiply
matching entries, and add. Vectors that point the same way score high. Take the query of the first
token, "the": [1, 0]. And the key of the third, "sat": [2, 0]. 1 × 2, plus 0 × 0, is 2. Against the
key of "cat", the score is 0. And against its own key, it is 1. Do this for every query with every
key, and we get a grid of nine scores: one for every pair of tokens. Read the first row. "The" finds
"sat" the most relevant, with a score of 2, and "cat" not relevant at all. In matrix form, the whole
grid is one product: QKᵀ. Why the transpose? Matrix multiplication pairs rows with columns.
Transposing K turns its rows, the keys, into columns, so every query row meets every key. The shapes
confirm it. Q is T × d_k: 3 tokens by 2 numbers. Kᵀ is 2 × 3. So the product is 3 × 3: T × T.

## [6:26] Step 2 · Scale by √d_k

Step two. We divide every score by √d_k, where d_k is the number of entries in each key vector. Here
d_k is 2, so we divide by √2, about 1.414. The score 2 becomes 1.414, and 4 becomes 2.828. Why
bother? A dot product is a sum of d_k terms. The longer the vectors, the more terms, and the larger
the scores tend to be. For random vectors, the spread of the scores grows like √d_k: about 2 when
d_k is 4, about 8 at 64, and about 32 at 1,024. Large scores cause trouble in the next step,
softmax, which raises e to the power of each score. A gap of only 10 between two scores becomes a
ratio of about 22,000 to 1. So softmax puts nearly all the weight on a single token. In that regime,
the gradients that flow back through softmax are tiny, and the model learns very slowly. Dividing by
√d_k cancels that growth. The scores keep a spread of about 1 at any dimension, and softmax stays
responsive.

## [7:46] Step 3 · Softmax

Step three turns scores into weights, with softmax from episode five: raise e to the power of each
score, then divide by the total. We apply it to each row separately, because each row belongs to one
token doing the looking. For the first row, the scaled scores are 0.707, 0 and 1.414. e to those
powers gives 2.03, 1 and 4.11. Their total is 7.14. Dividing each by the total gives 0.284, 0.140
and 0.576. These are the attention weights. Each one is positive, and the row adds up to one. The
token "the" gives 58 percent of its attention to "sat". "Cat" attends mostly to itself: 0.768. And
"sat", whose three scores were equal, spreads its attention evenly: one third each.

## [8:47] Step 4 · Blend the values

The weights say how much to take from each token. What we take is its value vector. Here are the
three values, stacked into the matrix V. Notice that a token's key and its value are different
vectors. How a token gets found, and what it then delivers, are learned separately. The new vector
for "the" is a weighted sum: 0.284 times its own value, plus 0.140 times the value of "cat", plus
0.576 times the value of "sat". Entry by entry: 0.284 plus 0.576 is 0.860. And 0.140 plus 0.576 is
0.716. So this token leaves attention as a new vector, [0.860, 0.716]: mostly the value of "sat",
some of its own, and a little of "cat". Doing this for every token at once is one more matrix
product: the weights times V. Three new vectors, one per token.

## [9:56] The whole thing in one line

Now we can read the formula at the heart of the transformer. It is called scaled dot-product
attention: dot products make the scores, and the square root scales them. QKᵀ: every query scored
against every key. Divided by √d_k: to keep the scores in a comfortable range. Softmax, row by row:
each token's scores become weights that are positive and sum to one. Times V: each token takes a
weighted sum of the value vectors. Follow the shapes. Q and K are T × d_k, so the scores and the
weights are T × T: one number for every pair of tokens. V is T × d_v, where d_v is the size of a
value vector. So the output is T × d_v: one new vector for each token. A matrix product, a division,
a softmax, and another matrix product. None of these is new. The breakthrough is the combination.

## [11:00] The attention matrix

The grid of weights is called the attention matrix. It is usually drawn as a heatmap: the brighter
the cell, the larger the weight. Read it row by row. Each row is one token doing the looking. Each
column is a token being looked at. And every row sums to one. A row can also be drawn as arcs. From
"the": a thick arc to "sat", and thinner ones to itself and to "cat". The thickness is the weight.
"Cat" looks mostly at itself. And "sat" looks at all three equally. Notice what the formula never
uses: the order of the tokens. Shuffle them, and each token still computes exactly the same weights.
That is why position information had to be added to the vectors, back in episode eight.

## [11:48] Attention follows the context

Now back to our sentence. Imagine a trained model has computed the queries and keys, and look at the
row of weights for "it". When the sentence ends in "tired", most of the weight lands on "animal". So
the new vector for "it" is built mostly from the value of "animal". Swap in "wide", and the weights
shift. Now "street" receives the most. These particular weights are illustrative. But the sentence
pair comes from the team that introduced the transformer, who observed this kind of shift inside one
of their trained models. How can a later word change where "it" looks? Attention is applied many
times, in layer after layer. Each pass mixes more context into every vector. So in later layers, the
queries and keys already reflect the whole sentence.

## [12:39] Attention in code

In code, the whole mechanism is four lines: scores, scaling, softmax, and the weighted sum. Run on
our three tokens, it prints the numbers we worked out by hand, and it matches PyTorch's built-in
attention function. For self-attention, the queries, keys and values come from three linear layers
applied to the token vectors: our three amber matrices. Five token vectors of size 8 go in. Q and K
come out 5 × 4, the weights 5 × 5, and the output 5 × 4. Here the three matrices hold just 96
numbers. In GPT-2 small, the query, key and value matrices of one layer hold about 1.8 million. And
that model applies attention in every one of its twelve layers.

## [13:31] What attention achieves

Let's step back. What has attention given us? Three things. First, context. Each token's vector is
now a mixture that depends on the whole sequence. "Bank" beside "river" and "bank" beside "loan"
finally get different vectors. Second, it is parallel. One operation serves every position, and all
tokens are processed at once, as a few matrix multiplications: the arithmetic that graphics
processors excel at. Third, distance does not matter. Any token can reach any other in a single
step. Older recurrent networks passed information along one token at a time, so distant words were
linked only through a long chain of steps. Attention was introduced for machine translation, by
Bahdanau and colleagues, in 2015. In 2017, Vaswani and colleagues built an entire model out of it,
in a paper titled "Attention Is All You Need". That model is the transformer.

## [14:33] Two things still missing

Two things are still missing. First, each token gets only one set of weights: one way of looking at
the sentence. But words relate to each other in several ways at once. The answer is to run several
attentions side by side, called heads. Second, in our example every token could see every other,
including those that come after it. But a model that predicts the next token must not look at the
future. That takes a mask. Both are coming up next.

## [15:03] Recap

Let's recap, with five key takeaways. One. An embedding is the same in every sentence. Attention
lets each token gather information from the others. Two. Every token gets a query, a key and a
value, each computed from its vector by a learned matrix. Three. The dot product of a query and a
key scores relevance. Dividing by √d_k keeps the scores in a range where softmax can learn. Four.
Softmax turns each row of scores into attention weights: positive, and summing to one. Five. Each
token's output is a weighted sum of all the values: softmax(QKᵀ / √d_k), times V.

## [15:50] Review questions

Here are five questions to check your understanding. Pause the video and try to answer each one out
loud. Why can a network applied to each token separately never tell the two meanings of "bank"
apart? What are a token's query, key and value for, and where do they come from? In QKᵀ, what does
the entry in row i and column j mean, and what shape is the result? Why are the scores divided by
√d_k before the softmax? And: one token's attention weights are 0.5, 0.5 and 0. What is its output?

## [16:29] Exercises

And two exercises. First: by hand, recompute the attention weights of "cat" without the scaling
step. Apply softmax directly to its scores, 2, 4 and 0. Is the row more peaked, or less? Second:
open the notebook for this episode, and change the number of tokens from five to twelve. Before you
run it, predict every new shape.

## [16:54] Next episode

In the next episode, we give attention several heads, add the mask that hides the future, and
assemble the complete transformer block around it. I'll see you there.

