# Episode 12: How an LLM Is Actually Trained

*Module 4 · How LLMs are trained and used*

> From a stream of text to one training iteration, repeated a million times

**Transcript** · Runtime: 16:29

## [0:00] Opening

A transformer with 124 million parameters begins its life as 124 million random numbers. It knows
nothing about language. In this episode, we follow the complete procedure that turns those random
numbers into a language model. It is called pretraining.

## [0:21] Previously: the complete model

Last time, we assembled the complete decoder-only transformer. Token ids go in. They become
embeddings, with positions added, pass through a stack of blocks, a final norm, and the vocabulary
projection. Out come logits, and softmax turns them into probabilities. Every position predicts its
own next token. For GPT-2 small, we counted every parameter: 124,439,808 of them. But we never asked
where their values come from. At the start they are random, and the predictions are meaningless.

## [0:57] Where the text comes from

Training begins long before any mathematics, with text. Enormous amounts of it. It is collected from
many sources: web pages, books, program code, and more. Raw text is messy, so it is prepared first.
Left-over markup is stripped out. Duplicate documents are removed. Boilerplate and low-quality pages
are filtered away. Our demo imitates this on a toy scale: 2,280 raw documents go in, and 2,000 clean
ones come out. Then the tokenizer from episode eight turns every document into token ids, and the
documents are joined end to end. The result is one enormous stream of integers. Ours has about
ninety thousand. A large model trains on hundreds of billions of tokens, or more. This step matters
more than it may seem. A model can only learn what its training data contains. What the data covers
well, the model handles well. What is missing, it cannot know. And errors and biases in the text are
learned as faithfully as facts.

## [2:05] Inputs and targets

How does a stream of ids become training examples? We need inputs, and a correct answer for each.
Think of reading a book with a card covering the next word. You guess, slide the card along, and see
whether you were right. Text is its own answer key. That is the idea behind everything that follows.
Cut a window out of the stream. Its length is the context length, T. For our course sentence, take
five tokens: The cat sat on the. These are the inputs, shown with their real GPT-2 ids. The targets
are the same text, shifted by one position: cat sat on the mat. Now, under every input token sits
the token that actually came next. Nobody had to label anything. Predicting each token from the ones
before it is called next-token prediction, or causal language modeling: causal, because a prediction
may depend only on the past.

## [3:02] One sequence, T examples

Now look closely. This one sequence is not one training example. It is five. At position one, the
model sees only "The", and must predict "cat". At position two, it sees "The cat", and must predict
"sat". And so on, to position five. All five are answered in a single forward pass, thanks to the
causal mask from episode ten. Each position attends only to itself and to earlier positions. So no
position can peek at its own answer. One pass over T tokens gives T predictions. With a context of
1,024 tokens, that is 1,024 training examples from one sequence. Notice what the model is fed.
Suppose that after "The", it would have guessed "dog". Position two still receives the true word,
"cat". During training, the model always continues from the real text, never from its own guesses.
This is called teacher forcing.

## [4:02] The forward pass

Now the training step itself. We take a batch: B sequences, each T tokens long. In our demo, 32
sequences of 32 tokens. The batch flows through the transformer exactly as in the last episode:
embeddings, blocks, final norm and projection. Out comes a tensor of logits, with shape (B, T,
vocabulary size): one score for every token in the vocabulary, at every position of every sequence.
Here that is 32 × 32 × 50,257: more than 51 million numbers from one small batch. Softmax turns each
of the 1,024 rows into a probability distribution over the next token.

## [4:51] A loss at every position

How good are these predictions? At each position, we look up one number: the probability the model
gave to the correct next token. The loss at that position is the cross-entropy from episode five:
−ln of that probability. A probability near one gives a loss near zero. A tiny probability gives a
large loss. Then we average over every position of every sequence: add up all B × T losses, and
divide by B × T. The result is one number, L. What should L be before any training? A freshly
initialized model finds all 50,257 tokens almost equally likely. So the correct token gets a
probability of about 1 in 50,257, and the loss should be ln 50,257 ≈ 10.82. Our untrained model
measures 10.89. Close, as expected. A very different value would point to a bug, so this is a
standard sanity check. A related measure is perplexity: e^loss. Here it is about 53,000: the model
is as unsure as if it were choosing among that many equally likely tokens.

## [6:12] Backpropagation through the transformer

Now the loss must become corrections. That is backpropagation: the chain rule from episode six.
Nothing about it changes. The gradient starts at the loss, flows back through the vocabulary
projection, through every block, last to first, and into the embedding tables. Remember the residual
connections. On the way back they act as a highway: the gradient travels along them directly, so it
does not fade in a deep stack. At the end, every parameter has its own gradient, ∂L/∂w: how much the
loss would change if that one number were nudged. A gradient has exactly the shape of its parameter.
A weight matrix of 128 by 512 gets a gradient of 128 by 512. In PyTorch, all of this is one line:
loss.backward().

## [7:06] Updating every parameter

Then the optimizer takes over. For LLMs, that is almost always AdamW, from episode seven: momentum,
a step size for every parameter, and weight decay. One step moves every parameter slightly, against
its gradient. In a large model, billions of numbers change at once. Three refinements keep this
stable. First, the learning rate is not constant. It climbs from near zero during a short warm-up,
while the freshly initialized model still produces wild gradients. Then it decays, so the last steps
are small and careful. Second, gradient clipping. We measure the length of the whole gradient. If it
exceeds a limit, we scale it down. The direction stays; only the step gets shorter. In our very
first step, the length was 5.83, so the gradient was scaled down to 1. Third, gradient accumulation.
A large batch may not fit in memory. So we run several small batches, and let their gradients add
up, without updating. Only then do we take one step. In our demo, four batches of 8 give the same
gradient as one batch of 32, up to rounding.

## [8:20] One training iteration

Let's put the whole iteration on one screen. Input tokens go in. The forward pass, in blue, produces
a prediction at every position. The loss, in red, compares the predictions with the targets. The
backward pass, in violet, computes a gradient for every parameter. And the update, in green, moves
every parameter a small step. In code, it is a handful of lines: get a batch, forward pass, loss,
clear the old gradients, backward pass, clip, and step. And then it repeats, with the next batch.
And the next.

## [8:56] Repeat, a million times

Here is the real training run of our small model. Watch the loss. In the first hundred steps, it
plunges from 10.9 to about 1. The model has learned which few tokens appear at all, and roughly in
what order. Then progress slows. The remaining gains come from subtler patterns, and take hundreds
of steps. After 1,000 steps, the loss is 0.78: a perplexity of about 2.2. The model now hesitates
between roughly two tokens, instead of fifty thousand. Our run takes a minute or two on a laptop. A
real LLM repeats this same iteration hundreds of thousands, even millions, of times. And every step
scores an enormous batch. Before training ends, the model has made hundreds of billions of
predictions, each one nudging its parameters.

## [9:49] Validation and checkpoints

Is the model learning patterns, or merely memorizing its text? As in episode seven, we hold back
text that it never trains on. Every so often, we pause and measure the loss on that held-out text:
the validation loss. In our run, the two curves stay together: 0.785 on the training text, 0.789 on
unseen text. What the model learned carries over. Now train the same model on only two percent of
the data. Its training loss keeps falling, but its validation loss turns around and climbs. It is
memorizing. That is overfitting. Long runs also get interrupted: machines fail, jobs are stopped. So
training regularly saves a checkpoint, like saving a game. A checkpoint stores every parameter, and
also the optimizer's state: AdamW's running averages, and the step number. With both, training
resumes exactly where it stopped. It is also how we keep the best model: the one with the lowest
validation loss.

## [10:56] Training at scale

One more practical matter: scale. A single processor would need far too long to train a large model,
so the work is spread across many GPUs. The basic method is data parallelism. Every GPU holds a copy
of the model, and receives its own share of the batch. Each computes the gradients for its share.
The gradients are averaged, and every copy applies the same update. It is gradient accumulation
again, done side by side instead of one after another. When a model is too large for one device, the
model itself is split, with different parts living on different GPUs. And much of the arithmetic
runs in 16-bit numbers instead of 32-bit. This is mixed precision: half the memory, and faster,
typically with almost no loss in quality. The engineering is formidable. But every one of those
machines is running the same iteration you just saw.

## [11:56] What the model has learned

So what has all this arithmetic achieved? Take one prediction: the token after "The cat sat on the".
Before training, our model gave "mat" a probability of about one in eighty thousand. After training,
it gives 0.66. And in the training text, "mat" follows those words 64 percent of the time. Nobody
wrote that rule into the model. Each time "mat" appeared in this context, one gradient step made
"mat" slightly more probable there. Each time "floor" appeared, "floor" gained a little. Now change
one word: "The bird sat on the". The prediction switches to "roof", and "mat" all but disappears.
The model has discovered that the answer depends on a word several positions back. Attention makes
that possible; training made it happen. This is how an LLM learns. Across an enormous corpus,
countless small nudges shape the parameters into a compressed model of the patterns in text:
grammar, facts, styles, and far subtler regularities.

## [13:02] Parameters are not neurons

One last question. What exactly is a parameter? It is a single number: one entry in a weight matrix,
a bias vector, or an embedding table. It is tempting to picture 124 million parameters as 124
million neurons. But that is not what the number counts. Take a layer with 4 inputs and 3 neurons.
Every neuron needs a weight for every input: 3 times 4 is 12 weights. Plus 3 biases. 15 parameters,
for 3 neurons. In general, n inputs and m neurons need n × m weights. Parameters count the
connections, not the units. In GPT-2 small, each feed-forward layer has 3,072 hidden units. Across
12 blocks, that is 36,864. Yet just one of its feed-forward matrices, 768 × 3,072, holds 2,359,296
weights. And the whole model has 124 million parameters. So a parameter is a connection strength,
not a unit. A model with billions of parameters has billions of adjustable connections, and far
fewer neurons.

## [14:19] Recap

Let's recap, with five key takeaways. One. Text is collected, cleaned and tokenized into one long
stream. A model can only learn what its data contains. Two. Targets are the inputs shifted by one,
so T tokens give T training examples in one forward pass. Three. One iteration: forward pass, cross-
entropy averaged over every position, backward pass, AdamW update. Four. A fresh model's loss is
about ln(vocabulary size). Warm-up, validation and checkpoints keep long runs on track. Five. A
parameter is one number, a connection strength. Parameters vastly outnumber neurons.

## [15:06] Check your understanding

Here are five questions to check your understanding. Pause the video and try to answer each one out
loud. How are the targets built from the inputs, and why does one sequence of T tokens give T
training examples? What is teacher forcing? A model has a vocabulary of 50,257 tokens. What loss do
you expect before any training, and why? What does gradient accumulation do, and when is it useful?
And a layer has 768 inputs and 3,072 neurons. How many weights does it have, and what does that tell
you about parameters and neurons?

## [15:48] Practice

And two exercises. First, by hand. A model has a vocabulary of 1,000 tokens. What loss should it
show before training, and what is its perplexity? And what if the loss falls to 2.3? Second, run
this episode's Python program. Then change the toy data so that the cat prefers the sofa, train
again, and watch the prediction follow the data.

## [16:15] Next episode

We now have a trained model: parameters that hold the patterns of language. Next, we put it to work,
and see how a trained model writes text, one token at a time. I'll see you there.

