# Episode 7: Gradient Descent and Training Neural Networks

*Module 2 · Neural networks from the ground up*

> From one step downhill to a network that has actually learned

**Transcript** · Runtime: 18:28

## [0:00] Opening

One step of learning made a tiny network a little less wrong. Real training repeats that step
thousands, even millions, of times. In this episode we follow that whole journey downhill: gradient
descent, and everything that makes it work in practice.

## [0:17] Previously: one step of learning

Last time, we worked through backpropagation on TinyNet, our network with two hidden neurons. A
forward pass gave a prediction of 1.058. The target was 2, so the loss was 0.444. Backpropagation
gave a gradient for every parameter, and the update rule moved each one a small step: w ← w − η ·
∂L/∂w. After that single update, the prediction rose to 1.258, and the loss fell to 0.275. That was
one step. What happens if we simply keep going?

## [0:56] Gradient descent: repeat the step

Let's find out. Every round has the same four parts: a forward pass, the loss, a backward pass, and
an update. Round two: the loss falls from 0.275 to 0.167. Round three: 0.100. After five rounds it
is 0.035. After ten, 0.002. After twenty, about 0.00001. Meanwhile the prediction climbs to 1.996:
almost exactly the target of 2. This is gradient descent, the idea from episode two, applied to a
whole network: compute the gradient, take a small step against it, and repeat. Notice the shape.
Each round removes roughly forty percent of the remaining loss, so progress is fast at first, then
slower and slower. In code, gradient descent is just a loop around the four lines from last episode:
forward pass, loss, backward pass, update.

## [1:57] The loss landscape

Why does this work? Imagine a network with only two parameters, w₁ and w₂. Every pair of values
gives some loss. Draw that loss as a height above each point, and we get a surface: the loss
landscape. Training starts at a random point, usually high up. The goal is to reach a low point.
Think of the hiker from episode two, in thick fog. She cannot see the valley, but she can feel which
way the ground slopes under her feet. That slope is the gradient: the two partial derivatives,
∂L/∂w₁ and ∂L/∂w₂, taken together. It points straight uphill. So she steps the opposite way. Each
parameter moves by its own partial derivative, times the learning rate η. Here the gradient is 0.764
in one direction and 1.25 in the other. With η = 0.1, she moves by −0.076 and −0.125. Then she feels
the slope again, and steps again. Step after step the loss falls, until she reaches the valley
floor, where the gradient is zero. One honest caveat. We can only draw two parameters. A real
network has millions or billions, and nobody can picture that many dimensions. But the arithmetic is
identical: one partial derivative, and one small step, for every parameter.

## [3:29] The learning rate

How big should each step be? That is set by the learning rate, η: a hyperparameter, which we choose
ourselves. Let's try three values on the simplest landscape there is: L = w², starting at w = −2.
With η = 0.02, each step is tiny. After twenty steps, the loss is still 0.78. Training works, but it
crawls. With η = 0.3, a handful of steps reaches the bottom. This is about right. With η = 1.05,
every step overshoots the minimum and lands higher up on the other side. The loss grows with each
bounce. Training diverges. TinyNet behaves the same way. With a learning rate of 3 instead of 0.1, a
single step sends its loss from 0.444 to more than 16. Too small wastes time. Too large destroys
progress.

## [4:29] Which examples make the gradient?

So far, TinyNet has learned from a single example. A real dataset has thousands, or billions, and
the true loss is the average over all of them. Here are 1,000 examples, and a model with two
parameters. We view its landscape from above, like a hiking map: every ring is a line of equal loss.
Option one: use all 1,000 examples for every update. This is batch gradient descent. The path is
smooth, because every gradient is exact. But each step costs a pass over the entire dataset. Option
two: use a single example, picked at random, for each update. This is stochastic gradient descent;
stochastic simply means random. Each step is a thousand times cheaper. But one example gives only a
noisy estimate of the gradient, so the path staggers. Option three, the one used in practice: a
small random group of examples, called a mini-batch. Here, 100. Most of the noise averages out, at
one tenth of the cost of the full dataset. Two more advantages: one batch fits in memory when the
whole dataset cannot, and a GPU can process all its examples in parallel. After reading the dataset
three times, batch gradient descent has taken 3 steps, and its loss is 2.87. Mini-batch gradient
descent has taken 30, and its loss is 0.52: almost the best this model can do.

## [6:02] Epochs, batches, iterations

Three words describe this bookkeeping. The batch size is the number of examples used for one update.
Here, 100. An iteration, or step, is one update of the parameters: one forward pass, one backward
pass, one update, on one batch. An epoch is one complete pass through the training data. With 1,000
examples in batches of 100, one epoch is 10 iterations. Then the data is shuffled, and the next
epoch begins. Five epochs make 50 iterations.

## [6:36] Where does descent end?

When does training end? As the ground flattens, the steps shrink and the loss stops improving. We
say training has converged. But converged to what? Our landscape has two valleys. Starting here,
descent reaches the deeper one, the global minimum, with a loss of 0.097. Starting a little further
right, it rolls into the other valley, and stops at 0.397. That is a local minimum: every direction
leads uphill, so gradient descent stays, even though a better point exists. Between the valleys lies
a third kind of place, a saddle point: downhill one way, uphill the other, and almost flat. A run
that passes close to it stalls on a plateau, before finally finding the way down. With millions of
parameters, research suggests that bad local minima are rare: every one of those directions would
have to curve upward at once. Most flat places are saddles and plateaus, and the minima that large
networks do reach are usually good enough. This is also why training needs so many iterations: each
step is small, and based on a noisy estimate from one mini-batch.

## [7:50] Underfitting and overfitting

A low training loss is not the real goal. We want a model that also works on examples it has never
seen. Here are twelve noisy measurements of a smooth curve. Let's fit three models, each more
flexible than the last. A straight line has 2 parameters. It is too simple to follow the data, so
its loss stays high. This is underfitting. A curve with 4 parameters follows the trend. A curve with
12 parameters, one for every data point, passes through all twelve exactly. Its training loss is
zero. But between the points it swings wildly. It has memorized the noise instead of learning the
pattern. This is overfitting. To detect it, we hold back data that the model never trains on, a
validation set, and measure the loss there too. On those unseen points, the 4-parameter curve scores
0.14. The curve that memorized scores almost 12. The same thing appears during training. Here a
small network trains on those twelve points. Its training loss falls to zero. But its validation
loss turns around and climbs. A widening gap between the two curves is the signature of overfitting.

## [9:05] Regularization

Techniques that fight overfitting are called regularization. Three are worth knowing. First, weight
decay, also called L2 regularization. We add a penalty to the loss: λ times the sum of all the
squared weights. λ is a small number that we choose. Now large weights cost something, so every
update also pulls each weight a little towards zero. Wild swings need enormous weights. On our
12-parameter curve, weight decay brings the validation loss from almost 12 down to 0.08. Second,
dropout. During training, a random fraction of the neurons is switched off at every step. No neuron
can rely on one particular partner, so the network must spread what it learns. When the model is
used, every neuron is on. And third, early stopping: end training when the validation loss stops
improving.

## [10:02] Where to start: weight initialization

Before the first step, every weight needs a starting value, and that choice matters more than you
might expect. Why not start them all at zero? Because then TinyNet's two hidden neurons compute the
same thing, and receive the same gradient and the same update. After twenty steps they are still
identical twins: the network is wasting a neuron. This is the symmetry problem. The cure is to start
from small random numbers. But how small? Follow a signal through ten layers. If the weights are a
little too small, it halves at every layer. After ten, it is a thousand times weaker. A little too
large, and it doubles at every layer: a thousand times stronger. The fix: scale the random weights
to the number of inputs each neuron has. More inputs, smaller weights. Then the signal keeps a
steady size. Two standard recipes do exactly this: Xavier, or Glorot, initialization for sigmoid and
tanh layers, and He, or Kaiming, initialization for ReLU.

## [11:08] Vanishing and exploding gradients

The same multiplying effect threatens the backward pass. Recall the chain rule. The gradient for an
early layer is a product of factors, one for each layer it passes through on the way back. One of
those factors is the slope of the activation function. For the sigmoid, that slope is never larger
than 0.25. So send a gradient back through ten sigmoid layers. Multiply by 0.25 ten times, and what
is left is about one millionth. The early layers receive almost no signal, so they barely learn.
This is the vanishing gradient problem. We measured it in a real ten-layer sigmoid network: the
first layer's gradient is about two million times smaller than the last layer's. The opposite can
happen too. With factors larger than 1, the product grows: 1.5, multiplied ten times, is already
about 58. These are exploding gradients, and they make training unstable. Modern networks defend
against both, and every one of these defences reappears inside the transformer. Activations like
ReLU, whose slope is exactly 1 for positive inputs, and its smoother relative GELU. Careful
initialization. Normalization layers. Residual connections, which we build in episode ten. And
gradient clipping, which shrinks any gradient that grows too large.

## [12:37] Momentum

The last ingredient is the optimizer: the rule that turns gradients into updates. Here is a long,
narrow valley. The floor slopes gently, but the walls are steep. Plain gradient descent bounces from
wall to wall, because the gradient points mostly across the valley. Along the floor, it creeps. Now
replace the cautious hiker with a heavy ball, which builds up speed and keeps going. This is
momentum. We keep a running sum of past gradients, called m, in which older gradients fade. At each
step, m ← β·m + g, where g is the new gradient. β is a number just below one, typically 0.9. The
weights then move along m instead of g: w ← w − η·m. Across the valley, successive gradients point
in opposite directions and partly cancel. Along it, they agree and add up. The ball swings at first,
but it keeps its speed along the floor.

## [13:36] Adam: a step size for every parameter

The most widely used optimizer goes one step further: Adam, short for adaptive moment estimation.
Adam keeps two running averages for every parameter. The first, m, is momentum again: an average of
recent gradients. The second, v, is an average of recent squared gradients. It measures how large
this parameter's gradients usually are. β₁ and β₂ control how quickly old values fade. Typical
choices are 0.9 and 0.999. Both averages start at zero, so at first they come out too small. A bias
correction fixes that. Divide m by 1 − β₁ᵗ, where t counts the steps so far, and treat v the same
way. We call the results m̂ and v̂. Then the update: w ← w − η · m̂ / (√v̂ + ε). ε is a tiny number
that prevents division by zero. That division is the key. A parameter with large gradients takes
smaller steps; one with small gradients takes larger steps. Every parameter gets its own step size.
In our valley, the first two gradients were −4 and 50. Yet Adam moved both parameters by the same
distance: 0.3, the learning rate.

## [15:04] Three optimizers, one valley

Here are all three in the same valley, sixty steps each. Plain gradient descent ends with a loss of
0.11. Momentum reaches 0.025. Adam reaches 0.005. One refinement completes the picture. AdamW
applies weight decay directly to the weights, as its own shrinking step, separate from the gradient.
This is called decoupled weight decay: every weight now decays at the same rate, untouched by Adam's
division. AdamW is the standard optimizer for training large language models.

## [15:42] Training an LLM: the same loop

Now we can say how a large language model is trained. It is the very same loop. The forward pass
sends a mini-batch of token sequences through the transformer. The loss is cross-entropy on next-
token prediction, from episode five. Backpropagation produces a gradient for every one of billions
of parameters. And AdamW updates them all. In PyTorch, the core of that loop is three lines: clear
the old gradients, backpropagate, and let the optimizer step. Then it repeats, hundreds of thousands
to millions of times, with careful initialization, normalization and gradient clipping keeping every
step stable. Since TinyNet, the principle has not changed. Only the scale.

## [16:29] Recap

Let's recap, with five key takeaways. One. Gradient descent repeats one loop: forward pass, loss,
backward pass, update. Two. The learning rate sets the step size: too small and training crawls, too
large and it diverges. Three. Mini-batches give cheap, slightly noisy gradients. One update is an
iteration; one pass over the data is an epoch. Four. Overfitting is validation loss rising while
training loss falls. Weight decay, dropout and early stopping fight it. Five. Good initialization
keeps gradients from vanishing or exploding, and AdamW is the standard optimizer for LLMs.

## [17:13] Check your understanding

Here are five questions to check your understanding. Pause the video and try to answer each one out
loud. What are the four parts of one gradient descent step? What goes wrong when the learning rate
is too small? And when it is too large? A dataset has 50,000 examples and the batch size is 100. How
many iterations make one epoch? Training loss keeps falling, but validation loss starts to rise.
What is happening, and what can you do? And what two running averages does Adam keep, and what is
each one for?

## [17:48] Practice

And two exercises. First, by hand. The sigmoid's slope is at most 0.25. How much of a gradient
survives three sigmoid layers? And five? Second, run this episode's Python program. Train TinyNet
with different learning rates, then push plain gradient descent just past its limit in the narrow
valley.

## [18:13] Next episode

We now know how a neural network computes, measures its error, and learns. Next, the course turns to
language: how text becomes numbers, through tokenization and embeddings. I'll see you there.

