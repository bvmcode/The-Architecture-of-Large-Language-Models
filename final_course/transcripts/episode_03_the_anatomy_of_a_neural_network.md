# Episode 3: The Anatomy of a Neural Network

*Module 2 · Neural networks from the ground up*

> One neuron, computed by hand — then wired into layers

**Transcript** · Runtime: 14:17

## [0:00] Opening

In episode one, we called a neural network a machine full of dials. But what is each dial attached
to? And what does the machine actually do with its numbers? In this episode we take the machine
apart, down to its smallest working piece: the artificial neuron. Then we put it back together,
layer by layer.

## [0:21] Where we are

A quick reminder of where we are. An LLM is a mathematical function: numbers go in, numbers come
out, and millions of adjustable dials, the parameters, decide what happens in between. In the last
episode, we collected the tools to describe such a function: vectors, the dot product, functions,
and the number e. Now we can open the box. Inside are thousands of small, identical units. Today we
study one of them, until nothing about it is mysterious.

## [0:55] Inspired by the brain, loosely

The word "neural" comes from biology. Your brain is made of tens of billions of nerve cells, called
neurons. A neuron receives signals through branches called dendrites. The cell body combines them.
And if the combined signal is strong enough, the neuron fires, sending a signal of its own down a
long fibre called the axon. In the 1940s and 50s, researchers borrowed that outline for a
mathematical unit: several inputs come in, they are combined, and one output goes on. But let's be
honest: the resemblance ends about there. A real neuron is a living cell, with chemistry and timing
that the artificial version simply ignores. An artificial neuron is just a small formula: a few
multiplications, an addition, and one function. The brain was an inspiration, not a blueprint.

## [1:50] Inputs, weights and bias

So what is in that formula? Let's build it from an everyday decision: should I go for a run this
evening? I weigh the evidence. How good is the weather? How tired am I? Suppose we put a number on
each. Those numbers are the neuron's inputs, also called features. Not all evidence counts equally.
So every input gets its own weight: a number that says how much that input matters, and in which
direction. Good weather pushes me toward yes, so its weight is positive. Tiredness pushes me toward
no, so its weight is negative. A weight near zero would mean: ignore this input. Then there is my
general attitude. Some people run in almost any conditions; others need a lot of convincing. That
built-in leaning is the bias: one extra number, added in whatever the inputs are. Notice the
difference. The inputs arrive from outside, and change every time. The weights and the bias belong
to the neuron. They are its dials.

## [2:53] Step 1 · the weighted sum

Now the mathematics. A neuron's first job is to boil all its evidence down to a single number. It
multiplies each input by its weight: w₁ times x₁, and w₂ times x₂. Then it adds the products
together, and adds the bias, b. The result is called the weighted sum, and throughout this course we
will write it as z. With more inputs, the pattern just continues: one weight for every input, and
still only one bias. And you have met this pattern before. Multiply two lists of numbers entry by
entry, and add up the results: that is the dot product from the last episode. So the whole step fits
in one short line: z = w · x + b. Here w is the vector of weights, and x is the vector of inputs.

## [3:46] Step 2 · the activation function

A weighted sum can be any number at all: 3, minus 40, a million. That is awkward if we want an
answer on a fixed scale, such as: how strongly does this neuron say yes? So the neuron has a second
step. It passes z through a function, called the activation function. The result is the neuron's
output, its activation: a = f(z). A classic choice is the sigmoid, written with the Greek letter
sigma: σ(z) = 1 / (1 + e^(−z)). The e is the constant from the last episode, about 2.718. But you do
not need to memorize the formula. Look at its shape instead. When z is very negative, the output is
close to zero. When z is very positive, it is close to one. And when z is exactly zero, the output
is one half. So the sigmoid squashes any number, however large, into the range from zero to one: a
smooth dial between "no" and "yes". It is not the only activation function, and modern networks
usually prefer others. Episode five explains them, and shows why a network cannot work without this
step.

## [5:02] One neuron, by hand

Let's compute one neuron by hand. Two inputs: x₁ = 1, and x₂ = 2. The weights are 0.8 and 0.2, and
the bias is −0.2. Step one: multiply each input by its weight. 0.8 × 1 = 0.8, and 0.2 × 2 = 0.4.
Step two: add. 0.8 + 0.4 = 1.2. Then the bias: 1.2 − 0.2 leaves z = 1.0. Step three: the sigmoid.
e^(−1) is about 0.368. Add one: 1.368. And 1 divided by 1.368 is 0.731. So this neuron's output, its
activation, is 0.731. Two multiplications, two additions and one function: that is everything a
neuron does. Keep this particular neuron in mind. It returns in the next episode, as one part of a
small network.

## [6:09] Turning the dials

Now let's see what the dials do. The inputs stay fixed, and we turn the first weight up, from 0.8 to
2. That connection grows stronger. z climbs to 2.2, and the output rises to 0.90. Turn it the other
way, through zero, down to −0.8. Now the first input argues against firing: z falls to −0.6, and the
output drops to 0.35. Put that weight back, and lower the bias instead: from −0.2 to −2.2. The
weighted sum shifts down by 2, whatever the inputs are. The neuron has become harder to switch on:
its output is now 0.27. Same inputs, different dial settings, different output. Learning, which we
reach in episode six, means finding good settings for these numbers.

## [7:04] The same neuron in Python

In code, a neuron is just as small. Here it is in plain Python, with no library doing the work for
us. The weighted sum starts from the bias, and a loop adds each weight times its input. The sigmoid
is a single line. And the neuron simply chains the two. Run it with our numbers, and it prints z =
1.0 and a = 0.731: exactly what we found by hand.

## [7:33] From one neuron to a network

A single neuron can only make one simple judgement. The power comes from connecting many of them,
arranged in layers. On the left is the input layer. It does no calculating: it just holds the
numbers we feed in. On the right is the output layer, which delivers the network's answer. And in
between are the hidden layers: hidden, because we never see their values from the outside. Now look
at the wiring. Each neuron receives the output of every neuron in the layer before it. A layer wired
like this is called fully connected, or dense. Every connection carries its own weight. Thick lines
are strong weights and thin lines are weak ones. Amber means positive, blue means negative. And
every neuron has its own bias. Data flows in one direction, from left to right. The outputs of one
layer become the inputs of the next. And each neuron along the way does exactly what we did by hand:
a weighted sum, then an activation.

## [8:37] Why layers? Features of features

Why stack layers, instead of using one enormous row of neurons? Because each layer builds on the one
before it. The first hidden layer sees only the raw inputs, so it can only pick out simple patterns.
The next layer sees those patterns, and can combine them into more complex ones. And so on, layer
after layer: features of features. In networks trained to recognize images, for example, early
layers tend to respond to edges, middle layers to corners and simple shapes, and later layers to
whole objects. Nobody assigns these roles. They emerge during training. And as we will see, a
language model processes text through a stack of layers in just the same spirit.

## [9:23] Counting the parameters

How many dials does a network have? Let's count them for this small one: 3 inputs, 4 hidden neurons,
2 outputs. Start with the first fully connected layer. Each of the 4 hidden neurons needs one weight
per input: 3 × 4 = 12 weights. And each of those 4 neurons has one bias: 12 + 4 = 16. The second
layer works the same way: 4 × 2 = 8 weights, plus 2 biases, makes 10. In total: 16 + 10 = 26
parameters. So here is the rule for any fully connected layer. The number of weights is inputs times
outputs. Then add one bias per output. Try it on an even smaller network: 2 inputs, 2 hidden
neurons, 1 output. 2 × 2 + 2 = 6. 2 × 1 + 1 = 3. Nine parameters in all. We will call this network
TinyNet. Its second hidden neuron is the one we just computed by hand, and it will stay with us
through the next several episodes. Count every parameter of GPT-2 small, the model from episode one,
and you arrive at about 124 million.

## [10:39] Parameters versus hyperparameters

This brings us to a distinction that matters for the rest of the course. The weights and biases are
the parameters. They are learned from data: training sets them, a little at a time, and nobody types
them in. But some choices are made before training begins. How many layers? How many neurons in
each? Which activation function? And how large should each adjustment be: the so-called learning
rate? These are the hyperparameters. They are chosen by people, guided by experience and experiment.
In the language of our machine: hyperparameters decide how many dials there are, and how they are
wired. Parameters are the positions of the dials.

## [11:21] Where this lives in an LLM

Finally: where does all of this live inside a large language model? Recall the stack of transformer
layers from episode one. Every one of those layers contains a fully connected network like the ones
we just drew. It is called the feed-forward part. In GPT-2 small, it has 3,072 hidden neurons, in
each of 12 layers: almost 37,000 neurons, every one computing a weighted sum followed by an
activation. The activation function there is not the sigmoid, and the other part of each layer,
attention, is still to come. But its ingredients are the same: weights, sums, and simple functions.
So the unit you computed by hand today is the basic building block of the whole machine.

## [12:11] Recap

Let's recap, with five key takeaways. One. A neuron is a small formula, loosely inspired by biology:
a weighted sum, then an activation function. Two. The weighted sum is z = w · x + b: each input
times its weight, added up, plus the bias. Three. The activation function turns z into the output, a
= f(z). The sigmoid squashes any number into the range 0 to 1. Four. In a fully connected layer,
every neuron receives every output of the layer before it. Five. Weights and biases are parameters,
learned from data. Layer and neuron counts are hyperparameters, chosen by people.

## [12:57] Review questions

Here are five questions to check your understanding. Pause the video and try each one. What two
steps does every artificial neuron perform? A neuron has inputs 3 and 1, weights 0.5 and −1, and
bias 0.5. What is its weighted sum z? What does the bias do, and how is it different from a weight?
How many parameters does a fully connected network with 4 inputs, 3 hidden neurons and 2 outputs
have? And is the number of hidden layers a parameter or a hyperparameter, and why?

## [13:35] Exercises

And two exercises. First, with pencil and paper: keep our neuron's weights and bias, but change the
inputs to 2 and −1. Work out the weighted sum, and then the activation. Second: run this episode's
Python program. Then change the list of layer sizes, and predict the parameter count before the
program prints it.

## [14:00] Next episode

In the next episode, we send numbers through a whole network: forward propagation. We will compute
TinyNet's output neuron by neuron, and then discover that an entire layer is just one matrix
multiplication. I'll see you there.

