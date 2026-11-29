# Episode 5: Activation Functions, Loss Functions, and Learning

*Module 2 · Neural networks from the ground up*

> How a network bends, how it scores its own mistakes, and what learning has to do

**Transcript** · Runtime: 18:14

## [0:00] Opening

Last time, our tiny network made a prediction: 1.058. The correct answer was 2. In this episode, we
give a network the two things it still lacks: the ability to bend, and a way to measure exactly how
wrong it is.

## [0:16] Previously: the forward pass

This is TinyNet, from the last episode: two inputs, two hidden neurons, one output. In the forward
pass, each hidden neuron computed its weighted sum, z, and passed it through the sigmoid function to
get its activation. The output neuron combined the two activations into the prediction, ŷ: 1.058.
But the target, y, was 2. The prediction misses by almost a full unit. That leaves two questions.
Why pass z through a sigmoid at all? And how do we turn that miss into a number the network can
learn from?

## [0:53] Take the activation away

Let's answer the first question with an experiment. Remove the sigmoid. Each layer now only
multiplies by its weights, and adds its bias. A function that only multiplies and adds is called
linear. Its graph is a straight line, or in higher dimensions, a flat plane. Layer one computes
W⁽¹⁾x + b⁽¹⁾. Layer two takes that result, multiplies it by W⁽²⁾, and adds b⁽²⁾. Now multiply out
the bracket. We get W⁽²⁾W⁽¹⁾x, plus W⁽²⁾b⁽¹⁾, plus b⁽²⁾. Look closely. W⁽²⁾W⁽¹⁾ is just one matrix.
And W⁽²⁾b⁽¹⁾ + b⁽²⁾ is just one vector. So two linear layers are exactly one linear layer, with a
different weight matrix and a different bias. The second layer added nothing.

## [1:51] The collapse, in numbers

Let's check with TinyNet's own numbers. Row times column, as in episode two: W⁽²⁾W⁽¹⁾ comes to 1.02
and 0. The combined bias, W⁽²⁾b⁽¹⁾ + b⁽²⁾, comes to −0.02. Now feed in our input, 1 and 2. The two-
layer route gives hidden sums of 0 and 1, and an output of exactly 1. The one-layer shortcut: 1.02 ×
1, plus 0 × 2, minus 0.02. Also exactly 1. The demo code tries a thousand random inputs: the two
routes always agree. And a hundred linear layers collapse just as easily as two. Put the sigmoid
back, and the output is 1.058, not 1. The network is no longer a straight line in disguise.

## [2:47] Bends add up

Why does this matter? Because the patterns worth learning are rarely straight. Suppose the correct
answers follow this curve. A linear network, however deep, can only draw a straight line. Training
can tilt it and shift it, but never bend it. So between the linear layers, we insert a function that
is not a straight line: an activation function, also called a nonlinearity. Here is the simplest
useful one. Zero for negative inputs, then a rising straight line. A single bend, like a hinge. Each
hidden neuron contributes one hinge, placed by its weight and bias. The next layer then adds the
hinges together. One. Two. Three. Each new hinge bends the line again, a little further along. Six
hinges follow the curve roughly. Twenty-four hug it. With enough hidden neurons, a network can match
any continuous curve as closely as we like. That is why activation functions exist: linear layers
supply the adjustable weights, and activations supply the bends.

## [3:54] Activation 1: linear

Let's meet the five activation functions you will come across most. First, the baseline: the linear,
or identity, activation. f(z) = z. Whatever goes in comes out unchanged. Its output can be any
number. Between layers, as we just saw, it is useless. But it is exactly right for a final layer
that must output any quantity. TinyNet's output neuron is linear.

## [4:21] Activation 2: sigmoid

Second, the sigmoid, which we met in episode three. σ(z) = 1 / (1 + e^(−z)). Here z is the neuron's
weighted sum, and e is the constant 2.718… from episode two. When z is very negative, e^(−z) is
huge, so the fraction is close to 0. When z is very positive, e^(−z) is tiny, and the fraction is
close to 1. So the sigmoid squashes any number into the range 0 to 1. −2 becomes 0.119. 0 becomes
0.5. 2 becomes 0.881. Its output can be read as a probability, so the sigmoid suits yes-or-no
outputs, and it was long the standard hidden activation.

## [5:13] Activation 3: tanh

Third, the hyperbolic tangent, written tanh. It is built from the same exponentials: (e^z − e^(−z))
/ (e^z + e^(−z)). It has the same S shape as the sigmoid, but its outputs run from −1 to +1, centred
on zero, which often makes training better behaved. Both S-shaped curves share a weakness. Far from
zero, they go flat. We say the neuron saturates. On a flat stretch, the slope is nearly zero. At z =
3, the slope of tanh is about 0.01: a hundred times flatter than at z = 0. Changing the input then
barely changes the output. In episode seven, we will see how that starves deep networks of their
learning signal.

## [6:04] Activation 4: ReLU

Fourth, the hinge we used a moment ago: the rectified linear unit, or ReLU. ReLU(z) = max(0, z). Max
means: take the larger of the two. If z is negative, the larger one is zero. If z is positive, the
larger one is z itself. −2 becomes 0. 2 stays 2. The outputs range from 0 upwards, without limit.
ReLU is very cheap to compute, and on the positive side it never saturates: the slope is exactly 1,
however large z becomes. That made deep networks far easier to train, and ReLU became the default
hidden activation of modern deep learning.

## [6:48] Activation 5: GELU

Fifth, the one that matters most for this course: the Gaussian error linear unit, or GELU, the
activation used inside GPT-style transformers. GELU(z) = z · Φ(z). The new symbol, capital phi, is a
function borrowed from statistics. Φ(z) is the standard normal cumulative distribution: the area
under the bell curve to the left of z. All that matters here is its shape: it climbs smoothly from 0
to 1. So think of Φ(z) as a probability-like weight: a dimmer switch. GELU multiplies z by that
weight. For large positive z, the weight is nearly 1, so z passes straight through, like ReLU. For
large negative z, the weight is nearly 0, and so is the output. In between, it blends smoothly. 1
becomes 0.841. −1 becomes −0.159: a small dip below zero that ReLU does not have. So GELU is a
smooth ReLU, with no sharp corner. GPT-2 uses it in every transformer block, and many newer models
use a close relative.

## [8:02] Five activations, side by side

Here are all five, side by side. Which one to use is a design decision, a hyperparameter. But there
has to be one, between every pair of linear layers.

## [8:14] Logits: the raw scores

Now to the very end of the network, where a language model must commit to a prediction. Recall the
course sentence: The cat sat on the… and five candidate next tokens: mat, floor, sofa, roof, moon.
The network's last layer is linear, and gives each candidate one raw score: 3.2 for mat, 2.1 for
floor, then 1.4, 0.3, and −1.0 for moon. These raw scores are called logits. A higher logit means
the model favours that token more. But logits are not probabilities: they can be negative, and they
do not add up to 1. Two honest notes. These five logits are invented for illustration. And a real
model outputs one logit for every token in its vocabulary: 50,257 of them in GPT-2.

## [9:08] Softmax: logits to probabilities

We want probabilities: numbers between 0 and 1, that add up to exactly 1. The function that turns
logits into probabilities is called softmax, and it has two steps. Step one: exponentiate. Raise e
to the power of each logit. e^3.2 is 24.53. e^2.1 is 8.17. Then 4.06, 1.35, and e^−1 is 0.37. This
does two useful things. Every result is positive, even for a negative logit. And gaps are stretched:
the front-runner pulls further ahead. Step two: normalise. Add up the five results: 38.47. Then
divide each one by that total. 24.53 divided by 38.47 is 0.638. Floor gets 0.212. Sofa, 0.105. Roof,
0.035. Moon, 0.010. Every value is now between 0 and 1, and together they add up to 1: a probability
distribution. As one formula: pᵢ = e^(zᵢ) / Σⱼ e^(zⱼ). Here zᵢ is the logit of token i, and the big
sigma means: add up over every token j.

## [10:37] Measuring the error

We can now compute a prediction. What we cannot yet do is say, with a number, how good it is. And
training is automatic: an algorithm must judge millions of predictions, with nobody watching. So we
need a rule that compares a prediction with the correct answer, and returns a single number. The
rule is a loss function. The number is the loss, written L. Think of a golf score: lower is better.
As the prediction approaches the target, the loss shrinks towards zero. As it moves away, the loss
grows. And one number is something training can push downhill, exactly like the optimization we met
in episode two. Different tasks need different loss functions. We will look at the two that matter
most: one for quantities, one for choices.

## [11:28] Mean squared error

First, tasks where the network predicts a quantity, as TinyNet does. The obvious measure is the gap
between prediction and target: ŷ − y. For TinyNet, that is 1.058 − 2 = −0.942. But a raw gap can be
negative, so over many examples, misses in opposite directions would cancel. So we square it.
(−0.942)² is 0.887. Squaring makes every error positive, and punishes large misses much more than
small ones: double the gap, and the loss quadruples. Average the squared errors over all n training
examples, and you have the mean squared error. In this course, for a single example, we write the
loss with a factor of one half: L = ½(ŷ − y)². For TinyNet, half of 0.887 is 0.444. The half changes
nothing essential: it is there because it cancels neatly when we take the derivative, in the next
episode.

## [12:37] Cross-entropy loss

A language model does not predict a quantity. It chooses among tokens, with a probability for each.
That calls for a different loss. In the training text, we know which token actually came next. Say
it was mat. Now look at one thing only: the probability the model gave to that correct token. If
that probability is close to 1, the loss should be near zero. If it is close to 0, the model was
badly wrong, and the loss should be large. One function does exactly this: the negative natural
logarithm. L = −ln p, where p is the probability given to the correct token. This is the cross-
entropy loss. Recall that the logarithm undoes the exponential. ln 1 is 0. And as p shrinks towards
0, −ln p climbs without limit. In our example, mat received 0.638. −ln 0.638 is 0.450: a modest loss
for a fairly good prediction. Now suppose the text had continued with moon instead. The model gave
moon about one percent. The loss jumps to 4.650: ten times larger.

## [13:55] Why cross-entropy suits language models

Why is cross-entropy the loss for language models? Three reasons. One. Predicting the next token is
classification: picking one item from the vocabulary. The loss looks only at the probability of the
token that actually came next. And since the probabilities must total 1, raising that one pushes all
the others down. Two. It punishes confident mistakes severely. Giving the correct token a
probability of 0.1 costs 2.3. Giving it 0.001 costs 6.9. Three. It averages cleanly. Every position
in a text yields one loss. Average them over billions of tokens, and you have exactly the number an
LLM is trained to minimise.

## [14:44] The same thing in code

In code, each of these is a line or two. Softmax: exponentiate, then divide by the sum. Cross-
entropy: run softmax, then take minus the log of the correct token's probability. The demo program
checks every hand-written function against PyTorch's built-in version. They agree: 0.450 for mat,
4.650 for moon.

## [15:10] What learning has to do

Let's assemble the pieces. An input goes in. The network, with its weights and activations, produces
a prediction. The loss function compares it with the correct answer, and returns one number. For
TinyNet, that number is 0.444. Now watch what happens when we change a single weight. Turn this one
from 0.9 up to 1.0. The prediction rises to 1.131, and the loss falls to 0.378. That is all learning
is: changing the weights so that the loss gets smaller. But we changed one weight, by guessing. A
real network has millions, or billions. Which ones should change? In which direction? And by how
much? Answering those questions, for every weight at once, is the job of an algorithm called
backpropagation.

## [16:02] Recap

Let's recap, with five key takeaways. One. Without a nonlinear activation function, any stack of
linear layers collapses into one linear layer. Two. Sigmoid and tanh squash and saturate; ReLU is a
hinge; GELU is a smooth ReLU, used in GPT-style transformers. Three. Softmax turns logits into
probabilities: exponentiate each one, then divide by the total. Four. A loss function reduces a
prediction's error to one number; mean squared error suits quantities. Five. Language models use
cross-entropy, minus the log of the probability given to the correct token; learning means making
that loss smaller.

## [16:48] Review questions

Here are five questions to check your understanding. Pause the video and try to answer each one out
loud. What happens to a network of linear layers if every activation function is removed? What are
the output ranges of sigmoid, tanh and ReLU, and what does it mean for a neuron to saturate? What
are the two steps of softmax, and what two properties do its outputs have? Why does squared error
square the gap, and why does this course put a factor of one half in front? A model gives the
correct next token a probability of 0.5. What is its cross-entropy loss?

## [17:29] Exercises

And two exercises. First, by hand: take the three logits 2, 1 and 0. Compute the softmax
probabilities, then the cross-entropy loss if the first token is correct, and again if the last one
is. Second: run this episode's Python program. Then swap TinyNet's sigmoid for ReLU, and predict
what will happen to the prediction and the loss.

## [17:55] Next episode

In the next episode, we take TinyNet's loss of 0.444 and send it backwards through the network,
using the chain rule to find out exactly how much each weight is to blame. That is backpropagation:
the mathematical heart of this course. I'll see you there.

