# Episode 15: Build a Tiny GPT From Scratch

*Module 5 · Building it and putting it together*

> Every part of the course as real code: written, trained on a laptop, and watched as it learns to write

**Transcript** · Runtime: 20:36

## [0:00] Title

For fourteen episodes, we have taken a large language model apart, piece by piece. Today we put it
back together, in real code. We will write a complete GPT-style model, train it on a laptop, and
watch it learn to write.

## [0:16] Everything we need

Everything we need has already been taught. Tokens and embeddings in episode eight. Attention in
nine. The transformer block in ten. The complete decoder-only model in eleven. The training loop in
twelve. And sampling in thirteen. So today there is no new theory. We assemble these parts into one
small program in PyTorch, with nothing imported ready-made. The whole model is 126 lines of code.
Training and generation add about two hundred more. We will build it in the order the data flows,
train it for a minute and a half, and then be honest about what a model this small cannot do.

## [0:58] Step 1 · Text becomes numbers

Step one: text has to become numbers. Our training text is about one megabyte of Shakespeare: a
little over 1.1 million characters. Production models split text into subword tokens, as we saw in
episode eight. We use the simplest tokenizer there is: every distinct character is one token. This
line builds the vocabulary. set(text) keeps each distinct character once, and sorted puts them in a
fixed order. There are 65: capital and small letters, punctuation, the space, and the line break. A
character's position in this list is its token ID. Encode looks up the ID of each character, so
"First Citizen" becomes thirteen integers. Decode maps integers back to characters.

## [1:48] The five hyperparameters

Next come the hyperparameters: the numbers we choose, rather than learn. Five of them define our
model. A vocabulary of 65 tokens. A context of 128: the model sees at most that many characters at
once. And every token vector has 128 numbers: that is d_model. Four attention heads in each block,
and four blocks. For comparison, GPT-2 small, our reference model, has about 50,000 tokens, a
context of 1,024, vectors of 768 numbers, and twelve heads in each of twelve blocks. The same five
dials. Much larger settings.

## [2:33] Step 2 · IDs become vectors

Step two: IDs become vectors. The model owns two tables of learnable numbers, both created as
embedding layers. The token table has one row for each of the 65 characters. The position table has
one row for each of the 128 positions. Every row is 128 numbers long. The forward pass begins here.
idx holds the token IDs: B sequences, each T tokens long. Each ID picks out its row of the token
table. That gives a tensor of shape B × T × d_model. The positions 0 to T − 1 pick out rows of the
position table, and we add the two. Now every vector says which character it is, and where it
stands.

## [3:22] Step 3 · Attention: the learned parts

Step three is the heart of the model: attention, where tokens exchange information. Its learnable
parts are four linear layers. W_Q, W_K and W_V turn each token vector into a query, a key and a
value, exactly as in episode nine. Each is a matrix of 128 × 128 weights. But we want four heads,
and we do not create four separate sets of matrices. Instead, each query of 128 numbers is cut into
four pieces of 32, one piece per head. So d_head, the d_k of our formula, is 32. In code, view cuts
the last dimension into 4 × 32, and transpose moves the head dimension forward, so every head gets
its own matrix of queries. The fourth layer, W_O, mixes the results of the heads back together at
the end.

## [4:21] Step 3 · Attention: the forward pass

Now the forward pass of attention, line by line, next to the formula from episode nine. Three lines
compute the queries, keys and values of every token, split into heads. Each has shape B × heads × T
× d_head. Then every query meets every key. The @ sign is matrix multiplication, and transpose swaps
the last two dimensions of k. This is QKᵀ. The result holds, for every sequence and every head, a T
× T grid of scores: one for each pair of tokens. We divide by √d_head, the square root of 32, to
keep the scores in a range where softmax can learn.

## [5:04] Step 3 · The causal mask, and the heads rejoin

The next two lines are the causal mask from episode ten. A token must never look at tokens that come
after it. Otherwise, predicting the next one would be cheating. When the model was created, we
stored a grid of ones on and below the diagonal, and zeros above it. Here are real scores from our
trained model, for the eight characters of "the king". masked_fill replaces every score above the
diagonal with −∞. Softmax turns each row into weights. e to the power −∞ is zero, so the future gets
a weight of exactly zero, and each row still sums to one. The weights then blend the value vectors.
transpose and reshape lay the four heads side by side again, and W_O mixes them. That is multi-head
causal self-attention, in a dozen lines.

## [5:59] Two small parts: layer norm and feed-forward

Two smaller parts complete the block. First, layer normalization. For each token's vector, we
compute its mean and its variance, subtract the mean, and divide by the standard deviation. Whatever
its scale was, the vector now has mean zero and variance one. Two learned vectors, γ and β, then
rescale and shift it. Second, the feed-forward network. A linear layer widens each token's vector
from 128 numbers to 512, GELU bends it, and a second linear layer narrows it back. It is the kind of
network we built in episodes three to five, applied to every token separately.

## [6:43] Step 4 · The transformer block

Now we can assemble the transformer block. Its constructor creates four parts: two layer norms, the
attention, and the feed-forward network. Its forward pass is two lines. Read the first from the
inside out: normalize x, run attention on the result, and add that to x itself. That addition is the
residual connection. The input skips around the sublayer, so attention only has to contribute a
change. The second line has the same shape: normalize, feed forward, add. Normalizing before each
sublayer is the pre-norm arrangement: our reference architecture from episode ten.

## [7:25] Step 5 · The whole model

The complete model is now short. The constructor creates the two embedding tables, a list of four
blocks, a final layer norm, and the output projection. Follow the forward pass upward. IDs become
vectors, and receive their positions. A loop sends them through the four blocks, one after another.
The shape never changes, but each vector absorbs more and more context. A final layer norm. Then the
output projection: a linear layer from 128 numbers to 65, one score for every character in the
vocabulary. Those scores are the logits. At every position, they say how strongly the model expects
each possible next character.

## [8:11] Tensor shapes through the forward pass

Let's check that with real tensors. Our file can run the forward pass in slow motion, and print the
shape at every stage. Here is one training batch. In go 64 sequences of 128 characters: a grid of
token IDs, 64 × 128. After the embeddings, every ID has become 128 numbers: 64 × 128 × 128. Inside
attention, queries, keys and values are split into 4 heads of 32. The scores form a 128 × 128 grid
for each head of each sequence. Joining the heads restores the original shape. The feed-forward
layer widens the last dimension to 512, and narrows it back. After four blocks, the output
projection gives 64 × 128 × 65: for each of 8,192 positions, a score for each of the 65 characters.

## [9:15] Counting the parameters

How many learnable numbers is that? We ask PyTorch to count them, component by component. The two
embedding tables hold about 25,000. Attention, in all four blocks, about 263,000. And the feed-
forward networks about 527,000: nearly two thirds of the model. In total: 824,832 parameters. Nearly
all of them start as small random numbers.

## [9:48] Step 6 · Targets and the loss

A random model must be trained, and training needs a loss. The data makes that easy. Cut a chunk of
text for the input, and the same chunk shifted by one character is the target. So at every position,
the target is simply the next character. After "F" comes "i". After "Fi" comes "r". The loss is the
cross-entropy from episode five: −ln of the probability the model gave to the correct character,
averaged over all B × T positions. What should it be before training? A model that knows nothing
spreads its probability evenly: 1/65 for each character. And −ln(1/65) is ln 65: about 4.17. Our
untrained model scores 4.21. It is just as ignorant as it should be.

## [10:44] Step 7 · The training step

Here is the entire training step: five lines, the loop from episode twelve. Take a batch: 64 random
chunks of text, with their shifted targets. Forward propagation: the model computes the logits and
the loss. Clear the gradients left over from the previous step. Then loss.backward() runs
backpropagation: it stores a gradient for every parameter of the model. Finally the optimizer, AdamW
from episode seven, moves every parameter a small step against its gradient. And then we repeat.
Five thousand times.

## [11:21] What backward() computes

But what does backward actually compute? PyTorch recorded every operation of the forward pass. Now
it applies the chain rule to each one, from the loss all the way back to the embeddings. This is
episode six, automated. We can check its first step by hand. For softmax followed by cross-entropy,
the gradient of the loss with respect to the logits has a simple form. The predicted probabilities,
minus the one-hot target, divided by N, the number of positions in the batch. Prediction minus
target: the same pattern as the output gradient of TinyNet in episode six. Here is one real
position. The model has read "the be", and the correct next character is "s". The model gave it a
probability of 0.115. So the gradient for "s" is negative: raising that logit would lower the loss.
For every wrong character it is positive, in proportion to its probability. We compute this formula
for all 8,320 logits of a small batch, and compare with autograd. The largest difference is less
than one billionth. And deep inside the model, nudging a single weight of W_Q changes the loss by
the amount its gradient predicts, to eight decimal places.

## [12:45] The real training run

So let's train. Step zero: the loss is 4.21, right beside ln 65. After one hundred steps, it is
already down to 2.53. The model has learned which characters are common. After a thousand steps,
1.50. And after all five thousand, the training loss is 1.13. That took 85 seconds on a laptop. The
dashed curve is the validation loss, measured on the last tenth of the text, which the model never
trains on. It ends at 1.54. As a perplexity, that is e to the power 1.54: about 4.7. The model began
as uncertain as a fair choice among 65 characters. Now it is as uncertain as a choice among fewer
than five. Notice the gap. From about step 2,500, the validation loss stays close to 1.54, while the
training loss keeps falling. With only one megabyte to learn from, the model has begun to memorize
its training text. That is overfitting, from episode seven.

## [13:56] Watching it learn to write

Numbers are one thing. Let's read what the model writes, starting from the same random seed each
time. Before training, every character is about as likely as any other. Pure noise. After one
hundred steps: still nonsense, but the mix of letters, spaces and line breaks is already right. From
a distance, it looks like text. After three hundred steps there are word-like pieces, and something
new: a name in capitals, a colon, and a new line. It has discovered that this text is a play. After
a thousand steps, most of the words are real English words. And after five thousand: speaker names,
lines of verse, punctuation in sensible places, and phrases like "I do beseech your cousin". Nobody
programmed any of this. It all came from one instruction, repeated five thousand times: predict the
next character.

## [14:54] Step 8 · Generation

That text was written by the last piece of our code: the generation loop from episode thirteen. Take
the most recent characters, at most 128, because that is all the model can see. Run the forward
pass. Keep only the logits at the last position: the prediction for the character that comes next.
For example, after "I am th", the trained model gives "e" a probability of 68 percent, and "a" 13
percent. Dividing the logits by a temperature reshapes this. At 0.5, "e" rises to 94 percent. At 1.5
it falls to 50, and unlikely characters get a real chance. Top-k keeps only the k largest logits,
and sets the rest to −∞. Then softmax, and multinomial draws one character according to those
probabilities. We append it to the sequence, and go around again.

## [15:54] What a tiny model is not

Our model works. Now let's be honest about how far it is from a production LLM. It reads single
characters, so it has to learn even spelling from nothing. Production models read subword tokens,
from vocabularies of tens or hundreds of thousands. It has seen one megabyte of text. GPT-3 was
trained on about 300 billion tokens, and more recent models on trillions. It has under a million
parameters. GPT-2 small has about 150 times as many, and today's large models have billions to
hundreds of billions. It can look back 128 characters: a few lines of the play. Modern context
windows hold thousands to millions of tokens. It trained for a minute and a half on a laptop. Large
models typically train for weeks, on thousands of specialised processors. And it has had no fine-
tuning: no instructions, no human feedback, nothing from episode fourteen. It cannot answer a
question. It can only continue Shakespeare. Most important, read its output closely. "And came you
in the dearer of an infant." The form is right. The meaning is not there. Our model has learned how
this text looks, and very little of what it says.

## [17:16] The same machine, in kind

And yet, in kind, it is the same machine. Embeddings, attention with a causal mask, feed-forward
layers, residual connections, normalization, and an output projection. Trained by the same five-line
loop: forward, loss, backward, update. Change the five numbers in our configuration to those of
GPT-2 small, and this very file builds a model of 163 million parameters. GPT-2 itself has 124
million, mainly because it shares one matrix between its embedding table and its output projection,
as we saw in episode eleven. Newer models refine the parts, with rotary positions, other
normalizations, or mixtures of experts. But what separates our tiny GPT from a production LLM is,
above all, scale: of data, of parameters and of compute. And then the fine-tuning that follows.

## [18:17] Recap

Let's recap, with five key takeaways. One. A complete GPT-style model is a short program: ours is
126 lines of PyTorch. Two. Token IDs become vectors, pass through four transformer blocks, and come
out as logits: one score per character. Three. Targets are the inputs shifted by one. An untrained
model's loss is about ln of the vocabulary size. Four. loss.backward() is the chain rule, automated:
at the logits, softmax minus one-hot, divided by N. Five. A tiny model learns the form of its text.
A production LLM is the same design at vastly greater scale.

## [19:04] Check your understanding

Here are five questions to check your understanding. Pause the video and try to answer each one out
loud. Our vocabulary has 65 tokens. Where does that number come from, and which two layers of the
model have a dimension of 65? For a batch of 64 sequences of 128 characters, what are the shapes of
the queries, of the attention scores, and of the attention output? Why is the mask applied by
setting scores to −∞ before the softmax, rather than by setting weights to zero after it? Before
training, the loss was 4.21. Why is that the value we should expect? Name three ways in which our
tiny GPT differs from a production LLM, and two things that are the same.

## [19:54] Practice

And two exercises. First: open the notebook for this episode. Build the model with one block instead
of four, and then with one head instead of four. Predict each parameter count before you run it.
Second: in the attention code, remove the masked-fill line, and train again. The loss drops almost
to zero. Explain why that is cheating, and what happens when you generate text.

## [20:22] Next

In the final episode, we step back and put everything together: the complete architecture of an LLM
in one continuous picture, for inference and for training. I'll see you there.

