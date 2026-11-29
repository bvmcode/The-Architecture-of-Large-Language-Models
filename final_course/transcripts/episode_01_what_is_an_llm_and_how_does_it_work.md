# Episode 1: What Is an LLM and How Does It Work?

*Module 1 · Understanding what an LLM actually is*

> A mental model of the whole system, before we open it up

**Transcript** · Runtime: 11:30

## [0:00] Opening

You type a question into a chat window. A moment later, a machine answers, in clear, fluent
sentences. What is actually happening inside that machine? In this course, we are going to open it
up, and understand every part.

## [0:16] What this course will give you

The machine is called a large language model, or LLM. It produces its answer one small piece at a
time, each piece chosen by an enormous mathematical function. By the end of this course, you will be
able to explain that function: how it turns text into numbers, how it processes them, and how it
learned to do so. We will assume no background in mathematics or machine learning. Every idea is
built from the ground up: first the intuition, then the picture, then the mathematics. In this first
episode, we build a mental model of the whole system. The details come later.

## [0:55] Where LLMs sit

Let's start by placing LLMs on the map. The broadest term is artificial intelligence: any technique
that makes a computer perform tasks we associate with intelligence. Inside it sits machine learning.
And here is the key shift. In traditional programming, a person writes the rules. Rules and data go
in; answers come out. Machine learning flips that around. We supply data together with the answers
we want, and the computer works out the rules for itself. Inside machine learning is deep learning,
which uses a particular kind of learner, called a neural network, built from many layers. And large
language models are deep learning systems trained on text. That is where we are headed.

## [1:43] A machine full of dials

So what is a neural network? For now, think of it as a machine with an input, an output, and a very
large number of adjustable dials. Numbers go in. The machine multiplies and adds them according to
its dial settings, and numbers come out. Change the dials, and the same input produces a different
output. Those dials have a proper name: parameters. Learning means finding dial settings that make
the outputs correct. Nobody sets the dials by hand. They start out random, and are adjusted
automatically, a tiny amount at a time, across billions of examples. Inside the box, the dials are
organized like this: layers of simple units called neurons, joined by connections. We will take this
apart in episode three.

## [2:33] Predicting what comes next

A language model is a neural network with one very specific job. Given some text, it predicts what
comes next. You already carry a simple one in your pocket. Your phone's keyboard suggests the next
word as you type. Take the sentence: the cat sat on the... what comes next? The model does not
answer with a single word. It gives every possible continuation a probability. "Mat": 64 percent.
"Floor": 21 percent. "Moon": about 1 percent. These particular numbers are made up for illustration,
but the principle is exact: the output of a language model is a probability for every possible next
piece of text.

## [3:17] Tokens

I keep saying "piece of text" rather than "word", and that is deliberate. Language models do not
read letters, or whole words. They read tokens. A token is a chunk of text: often a whole word,
sometimes part of a word, sometimes just a punctuation mark. Here is how one real tokenizer splits
our sentence. Six tokens. Notice that the space belongs to the word that follows it. Longer or rarer
words are broken into pieces. "Tokenization" becomes "Token" and "ization". Each token has a fixed
number, its token ID, in a vocabulary that typically holds tens of thousands to a few hundred
thousand entries. From this point on, the model never sees text again. It only sees these numbers.

## [4:06] What makes it large

So that is the "language model" part. What makes one "large"? Three things. First, parameters. A
model called GPT-2, released in 2019, had about 124 million of those dials in its smallest version.
GPT-3, one year later, had 175 billion. Models today range from a few billion to hundreds of
billions. Second, data. GPT-3 was trained on roughly 300 billion tokens of text. Reading that much,
for eight hours a day, would take a person about five thousand years. And third, compute. Adjusting
all those dials on all that text takes weeks or months of arithmetic, on thousands of specialized
processors.

## [4:55] How the dials get set

How do the dials get set? Through a process called training, and its core idea is surprisingly
simple. Take a piece of real text, written by a person. Hide the next token, and ask the model to
predict it. At first the dials are random, so the prediction is nonsense. But we know the right
answer; it is right there in the text. So we can measure how wrong the model was. That measurement
is called the loss. Then comes the crucial step. Every dial is nudged slightly, in the direction
that would have made the correct token more likely. Repeat this billions of times, over an enormous
amount of text, and the loss falls. The predictions become good. Notice that nobody labels anything
by hand. The text supplies its own answers, which is why it is possible to train on so much of it.

## [5:48] Why prediction looks like intelligence

This may sound too simple to explain what these systems can do. Predicting the next token: is that
not just fancy autocomplete? Consider what it takes to predict well. To finish this sentence, you
need a fact about the world. To finish this one, you need arithmetic. And for this one, you need to
follow the logic of a situation. A model that is pushed, billions of times, to get better at
prediction is pushed to capture grammar, facts, and patterns of reasoning, because all of them help.
Two honest caveats. Exactly how these abilities arise inside the network is still an active area of
research. And the model always produces what is likely, not what has been verified. Fluent text can
still be wrong.

## [6:35] Training versus inference

This gives us two very different phases in the life of a model. Training comes first. It is slow and
expensive. The model reads vast amounts of text, and its parameters change constantly. Inference is
what happens when you use the finished model. The parameters are frozen. Your prompt goes in, and
predictions come out. Training is like years of study. Inference is like answering one question,
using what was learned. So within a conversation, nothing is being learned in the training sense.
The parameters do not change. The model simply reads everything written so far.

## [7:15] The journey of a prompt

Now let's follow a prompt through the whole system, at inference time. Here is the complete journey.
Step one: tokenization. The text is cut into tokens, and each token is replaced by its ID. Step two:
embeddings. Each ID is swapped for a long list of numbers, called a vector, that represents the
token. Step three: the transformer layers. This is the heart of the model: a stack of dozens of
identical layers. In each layer, every token gathers information from the other tokens, using a
mechanism called attention, and then processes what it has gathered. Layer by layer, the vectors are
refined, until the last one holds what the model needs to predict what comes next. Step four: output
probabilities. The final vector is turned into a score for every token in the vocabulary, and the
scores into probabilities. Step five: choose the next token. One token is picked, according to those
probabilities.

## [8:18] One token at a time

And now the part that surprises many people. After all that work, the model has produced just one
token. To produce the next one, the new token is added to the end of the input, and the entire
process runs again. And again. And again. One token per trip through the network. That is why
answers appear piece by piece. The technical term is autoregressive generation: each output becomes
part of the next input. Everything a chat assistant writes, whether an essay, a program, or a poem,
is produced by this one loop.

## [8:55] The road ahead

That is the whole system from a distance. The rest of the course takes it apart, one piece at a
time. Next, we build the mathematical toolkit: vectors, matrices, and derivatives. Then neural
networks, from the ground up: how a network computes its output, how it measures its error, and how
it learns, through backpropagation and gradient descent. Then the transformer: tokens, embeddings,
attention, and the complete architecture. Then training and generation at full scale, and the
techniques used in modern systems. Finally, we build a small GPT from scratch in code, and put the
whole picture together.

## [9:36] Recap

Let's recap, with five key takeaways. One. An LLM is a neural network: a mathematical function with
billions of adjustable parameters, trained on text. Two. It reads and writes tokens: chunks of text,
each represented by a number. Three. Its one job is to output a probability for every possible next
token. Four. Training adjusts the parameters so that real text becomes more probable. Inference uses
the frozen parameters. Five. Generation is a loop: predict one token, append it to the input, and
run the model again.

## [10:16] Review questions

Here are five questions to check your understanding. Pause the video and try to answer each one out
loud. In one sentence, what does a language model compute? What is a token, and why is it not the
same thing as a word? What three things make a language model large? What changes inside the model
during training, but not during inference? And why does a chatbot's answer appear one piece at a
time?

## [10:45] Exercises

And two exercises. First: pick any sentence and stop halfway. Write down your top three guesses for
the next word, and give each a probability. You have just done by hand what a language model
outputs. Second: run the short Python program that comes with this episode. It builds a tiny next-
token predictor just by counting which word follows which, and generates text with the very same
loop.

## [11:13] Next episode

In the next episode, we assemble the mathematics we need: vectors, matrices, derivatives, and
probability. Only the parts we will actually use, each one tied to its job inside an LLM. I'll see
you there.

