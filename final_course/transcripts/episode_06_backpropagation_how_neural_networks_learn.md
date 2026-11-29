# Episode 6: Backpropagation: How Neural Networks Learn

*Module 2 · Neural networks from the ground up*

> The chain rule, worked number by number, from the loss back to every weight

**Transcript** · Runtime: 21:51

## [0:00] Opening

A brand-new neural network knows nothing. Its weights are random numbers, and its predictions are
wrong. In this episode, we work out exactly how a network discovers which weights to change, and by
how much. The method is called backpropagation, and it is how every large language model learns.

## [0:21] Where we left off

Let's pick up where we left off, with TinyNet: two inputs, two hidden neurons, one output. In the
forward pass, the inputs, 1 and 2, flowed through the weights and the sigmoid, and out came a
prediction: ŷ = 1.058. But the correct answer, the target y, was 2. The loss function turned that
gap into a single number: 0.444. TinyNet has nine parameters: six weights and three biases. Nine
dials. Which way should each one turn, and how far?

## [0:55] A random start

Why was the prediction so far off? Nobody has taught the network anything yet. Before training, the
parameters are just small random numbers. Random dials give an arbitrary prediction. The loss
measures how bad that is. For TinyNet, it is half the squared gap between prediction and target: L =
½(ŷ − y)² = 0.444. Now, a change of viewpoint. For learning, the input and the target are fixed.
What can vary is the parameters. Turn any dial, and the loss moves. So the loss is a function of all
nine parameters, and learning means finding dial settings that make it small.

## [1:39] Who is responsible?

But which dials should move? The prediction was produced by all nine parameters, working together.
Some contributed a lot to the error, others hardly at all. Working out who is responsible, and by
how much, is called the credit assignment problem. Here is an everyday version. A factory line has
four stations. Each one works on a part, and passes it on. At the end, an inspector measures the
finished product. It is too short. She does not interrogate every station. She hands a note to the
last one: this is how far off we were. That station works out how much its own setting mattered,
then passes a note back: this is how much your part mattered. The note travels backward, station by
station, and each one learns its share. One trip down the line, one trip back. That is the idea
behind backpropagation. To make it exact, we need to measure how much something mattered.

## [2:38] An experiment: nudge one weight

Let's measure it, with an experiment. Pick one weight: the first weight of the output layer, W⁽²⁾₁.
Its value is 0.6. Now nudge it by a tiny amount, from 0.6 to 0.601, and leave everything else alone.
Rerun the forward pass. The prediction creeps up, from 1.0580 to 1.0585. And the loss goes down,
very slightly. The weight changed by 0.001. The loss changed by −0.000471. Divide one by the other:
the change in the loss, per unit of change in the weight, is about −0.471. That ratio is what we
were looking for: how sensitive the loss is to this one weight. It is called the gradient of the
loss with respect to that weight. We could repeat this for all nine parameters, but each one costs a
complete forward pass. A language model has billions of weights: billions of forward passes, for a
single step of learning. Hopeless. Backpropagation gets every one of those numbers, exactly, in a
single backward sweep.

## [3:51] Gradients and partial derivatives

First, the notation. The sensitivity we just measured is written ∂L/∂w. Read ∂ as “a tiny change
in”. So this is a tiny change in the loss, L, divided by the tiny change in the weight, w, that
caused it, with every other parameter held fixed. It is called a partial derivative, because it
follows just one of the many things the loss depends on. Here is the loss, plotted against our
weight. At 0.6, the curve runs downhill, and its slope there is −0.471. Two things matter. The sign
gives the direction: negative means that increasing the weight lowers the loss. The size gives the
strength: a large value means the loss is very sensitive to this parameter; a value near zero means
it hardly matters. Collect the partial derivatives for all the parameters into one list, and you
have the gradient. For TinyNet, nine numbers. Backpropagation is the algorithm that computes them.

## [4:59] The computational graph

To see how, we need to look at the forward pass for what it really is: a chain of very simple
operations. Here it is in full. Each input is multiplied by a weight. The products are added,
together with a bias. Each sum goes through the sigmoid. The output layer does the same: multiply,
and add. Then we subtract the target, square, and halve. That is the loss. This is called a
computational graph. Every box is one elementary operation, and every arrow carries a number to the
next. Run it forward, from left to right, and the blue values appear, ending with 1.058 for the
prediction, and 0.444 for the loss. Why is this picture so useful? Each operation is so simple that
we know exactly how its output responds to its input. That is its local derivative. And the chain
rule, from episode two, tells us how to combine them: when operations are chained, their derivatives
multiply. So we start at the loss, and walk the graph backward, multiplying by one local derivative
at every step.

## [6:10] Step 1 · from the loss to the prediction

Step one. We start at the far right, and ask: how does the loss respond to the prediction? The loss
is L = ½(ŷ − y)². The derivative of something squared is two times that something. The two cancels
the one half, which is why the half was put there. And ŷ − y changes one-for-one with ŷ, so the
inside contributes a factor of 1. What is left is wonderfully simple: ∂L/∂ŷ = ŷ − y. The gradient at
the output is just the error. With our numbers: 1.058 − 2 = −0.942. It is negative, so raising the
prediction would lower the loss. That makes sense: the prediction was too small.

## [7:00] Step 2 · the output weights and bias

Step two. The prediction was built by the output layer: ŷ = w₁a₁ + w₂a₂ + b. Here w₁ and w₂ are the
two weights of W⁽²⁾, b is its bias, and a₁ and a₂ are the hidden activations. How does ŷ respond to
w₁? In this formula, w₁ is multiplied by a₁, and appears nowhere else. So the local derivative,
∂ŷ/∂w₁, is simply a₁: 0.5. Now the chain rule. The loss depends on ŷ, and ŷ depends on w₁, so we
multiply: −0.942 × 0.5 = −0.471. That is exactly the number our nudging experiment found. This time,
without a single extra forward pass. The second weight works the same way, with a₂: −0.942 × 0.731 =
−0.689. And the bias? It is simply added on, so its local derivative is 1, and its gradient is the
error itself: −0.942.

## [8:16] Step 3 · back to the hidden layer

Step three. To reach the first layer, the gradient has to keep travelling backward, through the
hidden activations. Take the same formula, but now ask how ŷ responds to a₁. This time a₁ is the
variable, multiplied by w₁. So the local derivative is the weight: 0.6. Multiply by the gradient
that arrived from the right: −0.942 × 0.6 = −0.565. That is ∂L/∂a₁. For the second hidden neuron:
−0.942 × 0.9 = −0.848. Notice what happened. The error was handed backward, and each hidden neuron
received a share in proportion to its weight. This is the note, travelling back down the factory
line.

## [9:11] Step 4 · the derivative of the activation function

Step four. Each hidden activation came out of a sigmoid: a = σ(z). To pass the gradient through it,
we need the derivative of the sigmoid itself, written σ′(z). Recall the formula: σ(z) = 1 / (1 +
e^(−z)). It is a chain of two steps: first compute u = 1 + e^(−z), then take 1/u. Two standard
results from calculus: the derivative of 1/u is −1/u², and the derivative of u is −e^(−z). The chain
rule multiplies them, and the two minus signs cancel. Now split that fraction into two factors. The
first is the sigmoid itself. The second works out to 1 minus the sigmoid. So the result is
remarkably tidy: σ′(z) = σ(z)(1 − σ(z)). The slope of the sigmoid can be computed from its own
output. Here it is as a curve. The slope is largest in the middle, where it reaches 0.25, and fades
toward zero at both ends, where the sigmoid goes flat.

## [10:27] Step 4 · through the sigmoid

Now the numbers. The first hidden neuron had z = 0, and an activation of 0.5. Its slope is 0.5 × 0.5
= 0.25. The second had z = 1, and an activation of 0.731. Its slope is 0.731 × 0.269 = 0.197. These
are local derivatives, so once again we multiply by the gradient arriving from the right. −0.565 ×
0.25 = −0.141. And −0.848 × 0.197 = −0.167. These are the gradients for the two weighted sums,
∂L/∂z⁽¹⁾. Notice how much smaller they are: a sigmoid always shrinks a gradient, to a quarter of its
size or less.

## [11:26] Step 5 · the first-layer weights

Step five, the last one. Each weighted sum was built just like the output: z₁ = w₁₁x₁ + w₁₂x₂ + b₁.
So the pattern repeats: the local derivative for a weight is the input it multiplies. For w₁₁, that
is x₁ = 1. For w₁₂, it is x₂ = 2. Multiply by the gradient waiting at z₁. −0.141 × 1 = −0.141. And
times 2: −0.283. The last digit looks odd only because we round for display; the unrounded values
are on screen. For the second neuron: −0.167 × 1 = −0.167, and −0.167 × 2 = −0.333. The two biases,
as before, simply take the gradient of their weighted sum: −0.141 and −0.167. That is all nine.
Every parameter in TinyNet now has its gradient.

## [12:37] One weight, the whole chain

Let's step back and follow one complete path, for w₁₁: the weight from the first input to the first
hidden neuron. It reaches the loss through a chain of four links. The weight changes z₁. z₁ changes
a₁. a₁ changes ŷ. And ŷ changes the loss. The chain rule says: multiply the four local derivatives,
one for each link. How the loss responds to the prediction: −0.942. How the prediction responds to
the activation: the weight, 0.6. How the activation responds to its weighted sum: the sigmoid's
slope, 0.25. And how the weighted sum responds to the weight: the input, 1. Multiply them together:
−0.141. Four small facts about four simple operations, and we know exactly how a weight deep inside
the network affects the final loss.

## [13:37] The pattern, in matrix form

With vectors and matrices, the whole backward pass fits in a few lines. At the output layer, the
weight gradient is the error times the hidden activations, and the bias gradient is the error
itself. Pass the error back through the weights, then multiply, element by element, by the sigmoid's
slope. At the first layer, that result times the inputs gives the weight gradients, and on its own
it gives the bias gradients. Look at the pattern. In every layer, the weight gradient is the
gradient arriving from the right, multiplied by the layer's input from the forward pass. That is why
the forward pass must come first, and why its values must be kept: the backward pass reuses them.
And notice where it all starts: with ŷ − y, from the loss function. Every gradient carries that
factor. If the prediction were perfect, every gradient would be zero.

## [14:36] One sweep backward

Here is the whole algorithm, on the network itself. First, the forward pass: blue values flow from
left to right, and we keep them. At the output, the loss function gives us the error, in red. Then
the backward pass. The gradient flows from the loss into the output layer, and from there back into
the hidden layer. Along the way, every weight and every bias picks up its own gradient, in violet.
One pass forward, one pass backward, and we have all nine. And the backward pass costs about as much
as the forward pass, whether there are nine parameters or nine billion. This is backpropagation:
short for the backward propagation of errors.

## [15:19] Which way to turn each dial

We have the gradients. How do we use them? Remember, a gradient is a slope: it tells us how the loss
changes when the parameter is increased. A positive gradient says: increase this parameter, and the
loss goes up. A negative gradient says: increase it, and the loss goes down. Either way, following
the gradient makes the loss larger. So we step in the opposite direction. That is why we subtract.
Here is the update rule: w ← w − η · ∂L/∂w. The new weight is the old weight, minus η times the
gradient. η, the Greek letter eta, is the learning rate: a small positive number, chosen by us, that
sets the size of the step. Here, η = 0.1. Try it on our weight: 0.6 − 0.1 × (−0.471). Subtracting a
negative adds, so the weight rises to 0.647, and we move downhill on the loss curve.

## [16:18] One step of learning

Now apply the same rule to all nine parameters at once. Every gradient was negative, so every
parameter moves up a little. The output weights go from 0.6 and 0.9 to 0.647 and 0.969, and the
output bias from 0.1 to 0.194. The first layer moves less, because its gradients were smaller. Now
run the forward pass again, with the new parameters. The prediction moves from 1.058 to 1.258:
closer to the target of 2. And the loss falls from 0.444 to 0.275. The network has just learned
something. Not much: one example, one small step. But repeat this loop many times, and you have
training.

## [17:11] Automatic differentiation

Nobody does this by hand for a real network. Frameworks such as PyTorch do it for us, with a
technique called automatic differentiation. Here is TinyNet in PyTorch. We create the parameters
with requires_grad=True, which tells PyTorch to track everything that happens to them. Then we
simply write the forward pass. As each line runs, PyTorch quietly records every operation in a
computational graph, like the one we drew. Calling loss.backward() walks that graph in reverse,
applying the chain rule at every node: exactly what we just did by hand. Afterwards, every parameter
has a field called .grad, holding the partial derivative of the loss with respect to that parameter.
Let's compare. On the left, the gradients we worked out by hand. On the right, PyTorch's. They are
identical. So automatic differentiation is not magic, and not an approximation. It is the chain
rule, applied mechanically, one operation at a time.

## [18:16] Inside a large language model

Where does this live in a large language model? Everywhere. An LLM is trained with exactly this
algorithm. The graph is vastly bigger, with billions of parameters, but it is still a chain of
simple operations, and the gradient still flows backward through all of them. What changes is the
loss. As we saw in episode five, a language model turns its logits, the raw scores, into
probabilities with softmax, and is scored with cross-entropy. In our illustrative example, the model
gave “mat” a probability of 0.638, so the loss was −ln 0.638 = 0.450. Here is a neat fact. For
softmax followed by cross-entropy, the gradient with respect to the logits is simply p − y: the
probabilities, minus the target. The target, y, is 1 for the correct token and 0 for all the others.
So for “mat” the gradient is 0.638 − 1 = −0.362, and for every other token it is just its
probability. Because we subtract the gradient, the update pushes the correct token's logit up, and
every other logit down, in proportion to its probability. That signal then flows backward through
every layer of the transformer, just as it did through TinyNet.

## [19:42] Recap

Let's recap, with five key takeaways. One. A gradient, ∂L/∂w, is how much the loss changes per unit
of change in a parameter: sign is direction, size is sensitivity. Two. A network is a graph of
simple operations; the chain rule multiplies local derivatives along each path. Three.
Backpropagation gets every gradient from one forward pass and one backward pass, reusing the forward
values. Four. To learn, subtract the learning rate times the gradient, because the gradient points
uphill. Five. PyTorch applies the same chain rule automatically, and LLMs are trained in exactly
this way.

## [20:27] Review questions

Here are five questions to check your understanding. Pause the video, and try to answer each one. In
words, what does the partial derivative of the loss with respect to a weight tell you? In TinyNet,
why is the gradient of an output weight equal to the error times a hidden activation? The sigmoid's
derivative is σ(z)(1 − σ(z)). What is its largest possible value, and where does it occur? Why do we
subtract the gradient instead of adding it? And what does PyTorch record during the forward pass,
and what does loss.backward() do with it?

## [21:06] Exercises

And two exercises. First: by hand, compute the gradient for w₂₁, the weight from the first input to
the second hidden neuron, as a product of four local derivatives. You should get −0.167. Second: run
this episode's Python program. Then change the target from 2 to 0.5, predict the sign of every
gradient, and check that all three methods still agree.

## [21:36] Next episode

We can now compute a gradient, and take one step downhill. In the next episode, we take many:
gradient descent, learning rates, batches, and the optimizers that train real language models. I'll
see you there.

