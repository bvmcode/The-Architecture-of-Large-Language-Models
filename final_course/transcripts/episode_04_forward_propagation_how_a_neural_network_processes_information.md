# Episode 4: Forward Propagation: How a Neural Network Processes Information

*Module 2 · Neural networks from the ground up*

> One input, followed through every neuron, with every calculation on screen

**Transcript** · Runtime: 15:31

## [0:00] Opening

A neural network is just a collection of numbers, until you push an input through it. Then, layer by
layer, those numbers produce an answer. In this episode, we follow one input through a small
network, and calculate every single step by hand.

## [0:17] Previously: one neuron

Last time, we took a single artificial neuron apart. It does two things. First, a weighted sum: each
input times its weight, added up, plus a bias. We call the result z. Second, an activation function.
We used the sigmoid, which squashes z into a number between 0 and 1. We call that result a, the
activation. Our example neuron took the inputs 1 and 2, and produced z = 1.0, then a = 0.731. Today,
we wire several neurons together, and follow the numbers all the way from input to output.

## [0:56] The network: TinyNet

Here is the network we will use for the rest of this module. We call it TinyNet. Two inputs on the
left. A hidden layer of two neurons, each using the sigmoid. And one output neuron on the right.
Every connection carries a weight, and each neuron in the hidden and output layers has its own bias.
That is nine parameters: six weights and three biases. For now, these values are simply given. How
good values are found is the subject of the next episodes. Whatever the data is, it must enter as
numbers, one per input neuron. Here: x₁ = 1 and x₂ = 2. The input layer does no arithmetic; it just
holds those values. Computing the output from the input, one layer after another, is called forward
propagation, or the forward pass. Think of an assembly line. Each station takes what the previous
one made, does one small job, and hands the result on. In a forward pass, nothing travels backward.

## [2:01] Hidden neuron 1, step by step

Let's start with the top hidden neuron, and go slowly. The first input, 1, travels along its
connection, and is multiplied by that connection's weight, 0.5. That gives 0.5. The second input, 2,
is multiplied by its weight, −0.3. That gives −0.6. Inside the neuron, the arriving values are
added, together with the neuron's bias, 0.1. 0.5 − 0.6 + 0.1 is exactly 0. That is this neuron's
weighted sum, z. Now the activation function. σ(0) = 0.5, so this neuron's activation, a, is 0.5. A
weighted sum of zero lands exactly in the middle of the sigmoid's range. Notice what just happened:
two numbers went into the neuron, and a single number came out.

## [2:58] Hidden neuron 2

The bottom hidden neuron receives the same two inputs, but it has its own weights, 0.8 and 0.2, and
its own bias, −0.2. 1 times 0.8 is 0.8. 2 times 0.2 is 0.4. Add the bias, −0.2, and the weighted sum
is 1.0. σ(1) = 0.731. This is exactly the neuron we computed by hand in the last episode. So the
hidden layer has turned the input, 1 and 2, into two new numbers: 0.5 and 0.731.

## [3:38] From one layer to the next

Here is the key idea of this episode. The outputs of one layer become the inputs of the next. The
output neuron never sees the original 1 and 2. It only sees 0.5 and 0.731. And it does the same job
as before. 0.5 times its weight, 0.6, is 0.3. 0.731 times 0.9 is 0.658. Add them, together with the
bias, 0.1, and we get 1.058. This output neuron is linear: it has no activation function, so its
weighted sum is the network's final output. A sigmoid here would trap the output between 0 and 1. A
linear output can be any number. We write that output as ŷ: a y wearing a hat. The hat marks it as a
prediction, the network's own guess. That was one complete forward pass. Two numbers went in, met
nine parameters along the way, and one number came out: 1.058.

## [4:44] One layer, one equation

Going neuron by neuron works. But real layers have thousands of neurons, so we need a compact way to
write a whole layer at once. This is where the matrices from episode two pay off. Take the weights
of hidden neuron 1, 0.5 and −0.3, and write them as a row. Write the weights of neuron 2 as a second
row underneath. Together they form the weight matrix of layer one, W⁽¹⁾. The small 1 in brackets is
the layer number, not a power. So each row of W holds the weights of one neuron. That is the thing
to remember. Stack the two inputs into a column vector, x, and the two biases into another, b⁽¹⁾.
Now multiply the matrix by the vector. Remember the rule: each row meets the column in a dot
product. Row one meets x: 0.5 times 1, plus −0.3 times 2. That is −0.1: the sum for neuron 1, before
its bias. Row two meets x: 0.8 times 1, plus 0.2 times 2. That is 1.2, for neuron 2. Add the bias
vector, and we get z⁽¹⁾: 0 and 1. Exactly the weighted sums we found neuron by neuron. So the whole
layer is one short equation: z = Wx + b. Then the activation function is applied to each entry
separately, giving the activation vector a⁽¹⁾: 0.5 and 0.731.

## [6:22] Layer two, the same way

Layer two works the same way. Its weight matrix, W⁽²⁾, has just one row, because the layer has just
one neuron. That row meets the activation vector: 0.6 times 0.5, plus 0.9 times 0.731, which is
0.958. Add the bias, 0.1, and there is our prediction again: ŷ = 1.058. Three short equations now
describe the entire network. Everything this network computes on the way forward is built from two
moves: multiply by a matrix and add a bias; then apply an activation function.

## [7:06] Keeping track of shapes

When you read or write neural network code, the most useful habit is to track the shape of every
matrix and vector: rows first, then columns. The input x has two rows and one column: 2 × 1. W⁽¹⁾ is
2 × 2: two rows, because the layer has two neurons; two columns, because each neuron takes two
inputs. For the multiplication to work, the columns of W must match the rows of x. The result keeps
the outer numbers: 2 × 1. b⁽¹⁾, z⁽¹⁾ and a⁽¹⁾ are all 2 × 1: one entry per neuron. W⁽²⁾ is 1 × 2:
one neuron, two inputs. And b⁽²⁾ and ŷ are 1 × 1: single numbers. Here is the general rule. A layer
with n inputs and m outputs has a weight matrix of shape m × n: outputs by inputs. Its bias has m
entries, one for each neuron. So the layer has m times n weights, plus m biases. Check it on
TinyNet: 4 plus 2 in layer one, 2 plus 1 in layer two. Nine parameters, just as we counted.

## [8:17] Any number of layers

Nothing changes when a network gets deeper. Here is a larger one: three inputs, two hidden layers of
four neurons each, and two outputs. To write the rule once, for every layer, we number the layers,
and give the input a second name: a⁽⁰⁾, the activations of layer zero. Then, for layer number l:
z⁽ˡ⁾ = W⁽ˡ⁾a⁽ˡ⁻¹⁾ + b⁽ˡ⁾. That layer's weights, times the previous layer's activations, plus that
layer's bias. And a⁽ˡ⁾ = f(z⁽ˡ⁾), where f is that layer's activation function. Apply those two lines
for layer one, then layer two, then layer three, and the forward pass is done. Watch the shapes as
the data moves. A 3 × 1 vector meets a 4 × 3 matrix, and becomes 4 × 1. A 4 × 4 matrix keeps it 4 ×
1. And a 2 × 4 matrix turns it into the 2 × 1 output. Each hidden layer re-describes the data as a
new list of numbers, and the next layer builds on that description. Mathematically, each layer is a
function, and the network feeds the output of one function into the next. That is called a
composition of functions. A deep network is nothing more mysterious than that: many simple steps,
chained together.

## [9:37] Many inputs at once

One more practical point. A real network almost never processes one input at a time. Suppose we have
three different inputs. We place them side by side, as the columns of a matrix: capital X.
Multiplying W⁽¹⁾ by that matrix, and adding the bias to every column, computes the weighted sums for
all three inputs in a single operation. Each column of the result belongs to one input. The first
column is our familiar 0 and 1. The weights did not change; only the data got wider. A group of
inputs processed together is called a batch. Graphics processors, or GPUs, are built for exactly
this: the same simple arithmetic, on millions of numbers at once. That is why neural networks are
written as matrix operations.

## [10:30] The forward pass in code

Let's check all of this in code, using PyTorch, a widely used library for building neural networks.
First, by hand. We type in the input, the two weight matrices, and the two biases, as tensors. Then
the forward pass is three lines. W1 matrix-multiplied by x, plus b1. The sigmoid. Then W2 times the
result, plus b2. It prints 1.058. In real projects, nobody types W times x plus b by hand. PyTorch
provides a ready-made layer, nn.Linear, which stores a weight matrix and a bias, and computes
exactly that. We create one layer with two inputs and two outputs, and one with two inputs and one
output, copy in our TinyNet values, and run the same input through. One detail: PyTorch expects each
input as a row, not a column, so the code turns x on its side. The arithmetic is unchanged. 1.058
again. The library layer and our hand calculation are the same mathematics.

## [11:40] Where this lives in an LLM

Where does this live inside a large language model? Everywhere. Every time an LLM predicts a next
token, it performs exactly one forward pass: numbers in at one end, through every layer in turn, and
a prediction out at the other. A reply of five hundred tokens means five hundred forward passes, one
after another. Those layers are more elaborate than ours, and we will build them in later episodes.
But inside every transformer block sits a feed-forward network, and it is precisely what we computed
today. W times x plus b. An activation function. And another W times x plus b. The difference is
scale. In GPT-2 small, the first of those weight matrices has 3,072 rows and 768 columns: more than
two million weights, in a single layer.

## [12:38] Prediction versus target

One last question. Our network predicted 1.058. Is that a good answer? That depends on what the
answer should have been. The correct value is called the target, and it is written as a plain y,
without the hat. For this example, the target is 2. The network said 1.058. The truth is 2. It is
off by almost a whole unit. That is no surprise: nobody has tuned these nine parameters yet. A
forward pass only produces a prediction. It cannot tell us how wrong that prediction is, or which
parameters to change. So: how do we measure the error? And how do we fix it? Those are the questions
for the next two episodes.

## [13:23] Recap

Let's recap, with five key takeaways. One. Forward propagation computes a network's output layer by
layer: each layer's outputs become the next layer's inputs. Two. Every neuron does two things: a
weighted sum of its inputs plus a bias, then an activation function. Three. A whole layer is one
matrix equation, z = Wx + b, then a = f(z). Each row of W holds one neuron's weights. Four. A layer
with n inputs and m outputs has a weight matrix of shape m × n. Five. TinyNet turns the input (1, 2)
into the prediction ŷ = 1.058. An LLM's forward pass is the same idea at enormous scale.

## [14:12] Review questions

Here are five questions to check your understanding. Pause the video and try to answer each one out
loud. In a forward pass, what does a neuron do with the values it receives? In the weight matrix W
of a layer, what does one row hold? A layer has 5 inputs and 3 neurons. What are the shapes of its
weight matrix and its bias? Why does TinyNet's output neuron see 0.5 and 0.731, rather than 1 and 2?
And what is the difference between ŷ and y?

## [14:47] Exercises

And two exercises. First: change TinyNet's input to 2 and 1, and compute the forward pass by hand.
The episode notes give the answer, and so does the program that comes with this episode. Second: run
that program, then give the hidden layer a third neuron. Before you run it again, write down the new
shapes of the weight matrices and biases.

## [15:13] Next episode

In the next episode: activation functions, loss functions, and what it means for a network to learn.
We will see why the activation step cannot be left out, and turn "off by almost one" into a single,
precise number: the loss. I'll see you there.

