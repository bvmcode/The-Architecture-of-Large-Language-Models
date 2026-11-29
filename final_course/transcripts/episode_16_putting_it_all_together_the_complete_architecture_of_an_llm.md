# Episode 16: Putting It All Together: The Complete Architecture of an LLM

*Module 5 · Building it and putting it together*

> One diagram, two flows: how a language model writes, how it learned, and how the two are connected

**Transcript** · Runtime: 14:24

## [0:00] Opening

Fifteen episodes ago, a machine that answers in fluent sentences was a mystery. Today, we draw that
entire machine as one picture. By the end, you will be able to explain every part of it: how it
writes text, how it was trained, and exactly how those two processes fit together.

## [0:20] From parts to a map

In the last episode, we built a small GPT from scratch: a tokenizer, embeddings, attention, feed-
forward layers, a loss, and a training loop. Every one of those parts had its own episode. Now we
step back, and connect them all into a single map.

## [0:39] The whole machine

Here it is: the complete architecture of a large language model, as it runs when you use it. Read it
from the bottom up. Text goes in at the bottom. A stack of transformer blocks does the work in the
middle. And at the top, one new token comes out. The colours mean what they have always meant: blue
for data flowing forward, amber for learned parameters. Let's travel through it, stage by stage,
with our usual sentence.

## [1:07] From text to vectors

Stage one: text. "The cat sat on the". To the machine, this is nothing but a string of characters.
Stage two: tokens. The tokenizer cuts the string into pieces from a fixed vocabulary, built by byte
pair encoding in episode eight. Here: five tokens. Stage three: token IDs. Each token is swapped for
its number in the vocabulary. From here on, the model sees only integers. Stage four: embeddings.
Each ID selects one row of the embedding matrix: x = E[id]. Five tokens become five vectors of 768
numbers each. E is amber, because it is learned: in GPT-2 small, 38.6 million parameters live in
that one table. Stage five: positional information. A second learned table, P, holds one row per
position. That row is simply added: x = E[id] + P[position]. Now each vector says what the token is,
and where it is. Many newer models encode position by rotating vectors inside attention instead: the
RoPE of episode eleven.

## [2:20] Inside a transformer block

Stage six: the transformer blocks. The five vectors enter block one, and climb through it side by
side, one track per token. Stage seven is what happens inside: attention and feed-forward layers.
First, the vectors are normalized, rescaled to a standard size, so that the numbers stay well
behaved. Then, attention, from episodes nine and ten. Each token forms a query, scores it against
the keys of the tokens before it, and collects a weighted mix of their values. As a formula:
softmax(QKᵀ / √d_k) V. Twelve heads do this in parallel, and a mask hides the future. The result
does not replace the vector. It is added to it: x + f(x). That bypass is the residual connection.
After a second normalization comes the feed-forward network, the layers of neurons from episodes
three and four: W₂ · GELU(W₁x + b₁) + b₂. It widens each vector to 3,072 numbers, applies the
activation, and narrows it back to 768. Again, the result is added. Now zoom out. That was one
block. GPT-2 small stacks twelve, identical in structure, each with its own parameters. And through
all of them, the shape never changes: five vectors go in, and five come out, each one now informed
by its context.

## [3:56] From vectors to the next token

Stage eight: logits. After a final normalization, the vector at the last position is multiplied by
the unembedding matrix: z = U h. That gives one raw score for each of the 50,257 tokens in the
vocabulary. Stage nine: softmax, from episode five. The probability of token i is e to its logit,
zᵢ, divided by the sum of e to every logit: pᵢ = e^(zᵢ) / Σⱼ e^(zⱼ). Every token now has a
probability, and together they sum to one. In our illustrative example, "mat" receives 0.638. Stage
ten: next-token selection. One token is drawn from that distribution: the most likely one, or a
sample shaped by temperature, top-k or top-p, as in episode thirteen. Stage eleven: generated text.
The chosen ID, 2603, is turned back into characters: " mat". One trip through the entire network has
produced exactly one token.

## [4:59] The generation loop

To write more, the new token is appended to the input, and the forward pass runs again. And again.
This is the autoregressive loop from episode one. Recomputing everything for the old tokens would be
wasteful: their keys and values do not change. So each block stores them, in the KV cache, and only
the newest token is processed. And notice what did not happen anywhere on this journey. Not a single
parameter changed. At inference, the amber is frozen.

## [5:31] The training flow

So where did those parameters come from? From training. Watch the same diagram, with one thing added
at the top. Training begins with data: real text, tokenized exactly as before. The difference is
that we already know which token comes next. The forward pass is identical. Same embeddings, same
blocks, same logits, same softmax. But instead of choosing a token, we check the answer. The loss,
L, is minus the logarithm of the probability given to the correct token: L = −ln p(correct token).
Here, −ln 0.638 = 0.450. Then comes the step that inference never takes: backpropagation. The chain
rule carries the loss backward, down through every block, along the residual connections, and into
the embedding tables. It leaves a gradient, ∂L/∂w, on every single parameter: how much the loss
would change if that parameter were nudged. Finally, the update: w ← w − η · ∂L/∂w, where η is the
learning rate. Every amber number shifts slightly, toward making "mat" more likely. In practice,
every position of every sequence in a batch is scored at once, AdamW does the updating, and the loop
repeats over billions of tokens. What remains at the end is the set of trained parameters.

## [6:58] Two flows, one network

Now place the two flows side by side, over one shared network. They share the most important thing:
the same forward pass, through the same parameters. From token IDs to probabilities, the arithmetic
is identical. Training runs that forward pass on text whose next token is known, adds a loss and a
backward pass, and changes the parameters. Inference runs only the forward pass, with the parameters
frozen, and feeds its own output back in. So the parameters are the only thing that connects the
two. Training writes the parameters. Inference reads them. Everything a model knows was written into
those numbers during training. Everything it says is read back out of them, one forward pass at a
time. The techniques of episode fourteen sit on this same picture. Fine-tuning and LoRA are more
writing: a further, smaller round of training. Quantization and distillation produce a more compact
set of parameters, so the reading gets cheaper. And retrieval leaves the parameters alone: it only
adds text to the prompt.

## [8:09] The same machinery underneath

And underneath the whole diagram lies the machinery of module two. Here it is, as one chain. A
neuron computes a weighted sum, z = w · x + b, and then an activation, a = f(z). A layer does this
for many neurons at once: z = Wx + b. Forward propagation composes layers. For TinyNet, that gave a
prediction of 1.058. A loss measures the error: 0.444. Backpropagation applies the chain rule, to
get ∂L/∂w for every parameter. Gradient descent subtracts a small multiple of it. After one update,
TinyNet's loss fell to 0.275. A transformer is this same machinery, arranged around attention.
Weighted sums, simple functions, and the chain rule: the big diagram needs nothing more.

## [9:06] One forward function, two uses

The program that comes with this episode makes the relationship concrete. It defines one small
transformer, with a single forward function. Generation calls it, takes the softmax of the last
position, samples a token, and appends it. Training calls the very same function, and then adds
three things: cross-entropy, a backward pass, and an optimizer step. After one such step, all 27,456
of its parameters have changed, and the loss on that batch has dropped from 2.878 to 2.289.
Generating changed none of them.

## [9:45] Explain it to a friend

So here is the whole story, the way you might tell it to a curious friend. A language model is a
function. Text goes in, and a probability for every possible next token comes out. The text is cut
into tokens, and each token becomes a vector of numbers, with its position mixed in. The vectors
climb through a stack of identical blocks. In each one, attention lets every token gather
information from the tokens before it, and a small neural network processes what was gathered. At
the top, the last vector becomes a score for every token in the vocabulary, and softmax turns the
scores into probabilities. The model picks one token, appends it, and runs again. That loop writes
the answer, one token at a time. And how does it know anything? Before all this, the same network
read an enormous amount of text, predicting each next token. Each time, a loss measured how wrong it
was, backpropagation traced that error back to every parameter, and each one was nudged to do
slightly better. Billions of small nudges later, the parameters hold everything the model knows.
That is a large language model.

## [11:01] What we did not cover

Before we finish, an honest look at what this course did not cover. We know exactly which arithmetic
a model performs. But what the learned parameters actually compute, which numbers carry which ideas,
is far less understood. Interpreting them is an active area of research. Evaluation, safety and
alignment, multimodal models that also take in images and sound, and agents that call tools: each is
a large subject of its own. And keep the objective in mind. The model produces what is likely, not
what has been verified. Fluent text can still be wrong.

## [11:41] Where to go next

Where should you go from here? Three suggestions. First, read the paper that introduced the
transformer: "Attention Is All You Need", by Vaswani and colleagues, 2017. You now have what you
need to follow it. Second, for depth on the foundations: the textbook "Deep Learning", by
Goodfellow, Bengio and Courville. And for practice, the PyTorch documentation. Third, and most of
all: rebuild the tiny GPT yourself, then extend it. Nothing teaches like making it work.

## [12:15] Recap

Let's close with five takeaways, this time for the whole course. One. An LLM is one function: tokens
in, a probability for every possible next token out. Two. Text becomes token IDs, then vectors,
which climb through blocks of attention and feed-forward layers. Three. Logits become probabilities
through softmax; one token is chosen, appended, and the pass runs again. Four. Training runs the
same forward pass on known text, then adds a loss, backpropagation and an update. Five. Training
writes the parameters; inference reads them. The rest is weighted sums and the chain rule.

## [12:58] Review questions

Five last questions, spanning the whole course. Pause, and answer each one out loud. What goes into
one forward pass of a language model, and what comes out? In softmax(QKᵀ / √d_k) V, what is the job
of each of the four parts? Why does a transformer block add each sublayer's output to its input,
instead of replacing the input? What do the training flow and the inference flow share, and what
does training add? Follow a single weight through one training step. How does it get its gradient,
and how is it updated?

## [13:38] Exercises

And two capstone exercises. First: explain the full pipeline out loud in three minutes, using only
the diagram. The inference flow, the training flow, and how the two are related. Second: run this
episode's program, and find the one forward function that both flows call. Then modify the tiny GPT
from the last episode: more blocks, more heads, a wider model. Watch the parameter count, the
shapes, and the loss.

## [14:09] Course complete

That completes the course. You began with a mystery, and you now hold the whole machine in your
head: every stage, every formula, and how it learned. Thank you for watching. Now go and build
something.

