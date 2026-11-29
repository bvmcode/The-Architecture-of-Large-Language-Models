# Episode 2: The Mathematics You Need to Understand Neural Networks

*Module 1 · Understanding what an LLM actually is*

> Vectors, matrices, derivatives and probability — only the parts we will use

**Transcript** · Runtime: 18:22

## [0:00] Opening

Inside a language model there are no words, and no sentences. There are only numbers, being
multiplied and added, billions of times. In this episode, we collect the small set of mathematical
tools we need to follow them, and we build each one from scratch.

## [0:18] From dials to numbers

Last time, we met the large language model as a machine: a mathematical function with billions of
adjustable dials, called parameters. Text goes in as numbers. The machine multiplies and adds. And
numbers come out: a probability for every possible next token. So to understand what happens inside,
we need the language of numbers. Four small toolkits will do. Linear algebra, to organize numbers
and combine them. Functions, to transform them. Calculus, to work out how each dial should change.
And probability, to make sense of the output. We will take only the parts we need, and tie each one
to its job later in the course.

## [1:03] Scalars, vectors, matrices, tensors

Let's start with how numbers are organized. A single number on its own is called a scalar. Put
several numbers in an ordered list, and you have a vector. This one holds four numbers, so we say it
has four dimensions. Arrange numbers in a grid of rows and columns, and you have a matrix. This one
has two rows and three columns: its shape is 2 × 3. Stack several grids behind one another, and you
get a block of numbers. The general word, for any number of directions, is tensor. The shape of a
tensor lists how many numbers lie along each direction. Here is where each one lives in a language
model. A token's embedding is a vector: in GPT-2 small, a list of 768 numbers. The dials of a layer
are stored in a matrix. And a batch of sentences moving through the model is a three-dimensional
tensor.

## [1:59] Adding and scaling vectors

A vector with two numbers can be drawn as an arrow. The first number says how far to go right; the
second, how far to go up. To add two vectors, add the matching entries: 3 + 1 is 4, and 1 + 2 is 3.
As a picture: walk along the first arrow, then along the second. The sum is the arrow to where you
end up. To scale a vector, multiply every entry by the same number. Multiplying by two gives an
arrow twice as long, pointing the same way. A transformer does both, constantly. Each layer computes
a small correction, and adds it to the token's vector.

## [2:39] The dot product

Now the most important operation in this course: the dot product. It takes two vectors of the same
length, and returns a single number. The recipe: multiply the matching entries, first with first,
second with second, third with third. Then add up the results. 2 × 4 is 8. 1 × −1 is −1. 3 × 2 is 6.
Added together: 13. In symbols: a · b = a₁b₁ + a₂b₂ + a₃b₃. The small numbers simply say which entry
we mean. What does that single number tell us? It measures how well the two vectors line up.
Pointing the same way, the dot product is large and positive. At a right angle, it is exactly zero.
Pointing opposite ways, it is large and negative. So the dot product is a similarity score, and a
language model computes it constantly. In episode three, a neuron will turn out to be a dot product
of its inputs and its dials. In episode nine, attention will use dot products to score how relevant
one token is to another.

## [3:51] Matrix times vector

Next, we multiply a matrix by a vector. It sounds like a new operation, but it is just several dot
products, stacked. Take the first row of the matrix, and take its dot product with the vector: 2 ×
1, plus 0 × 2, plus 1 × 3. That gives 5. Now the second row: 1 × 1, plus 3 × 2, plus −1 × 3. That
gives 4. One dot product per row. So this matrix, with two rows, turns a vector of three numbers
into a vector of two. Look at the shapes. The matrix has three columns, and the vector has three
entries. Those must match, or the entries cannot pair up. This is the engine of every neural
network. In episode four, one layer will be exactly this: a matrix of dials, times a vector of
inputs.

## [4:45] A matrix moves vectors

There is also a picture for this. A matrix is a machine that moves vectors: an arrow goes in, and
comes out somewhere new. This matrix stretches everything sideways. The arrow at (2, 1) lands at (4,
1). This one rotates everything by a quarter turn. The same arrow lands at (−1, 2). Different
numbers in the matrix give a different movement. Learning means finding the movements that are
useful.

## [5:13] Matrix times matrix

We can also multiply a matrix by another matrix. The idea is the same once more: rows meet columns.
For the top-left entry of the answer, take row one of the first matrix and column one of the second.
Their dot product is 8. Row one with column two gives 5. Row two with column one gives 6. Row two
with column two gives 2. This gives us the shape rule. Write the two shapes side by side: 2 × 3,
then 3 × 2. The inner numbers must match. The outer numbers give the shape of the result: 2 × 2. If
the inner numbers differ, the multiplication is simply not defined. Why multiply matrices at all?
Because it lets a network process many vectors in one step: a whole sentence, or a whole batch of
sentences.

## [6:04] The transpose

One last matrix operation: the transpose. It flips a matrix over its diagonal, so that rows become
columns, and columns become rows. A 3 × 2 matrix becomes a 2 × 3 matrix. We write the transpose with
a small raised T. Why would we want that? To make shapes fit. In episode nine we will meet two
matrices, called Q and K, each with one row per token. Q times K is not defined: the inner numbers
are 2 and 3. But Q times Kᵀ fits: the inner numbers are 2 and 2. And the result is 3 × 3: one dot
product for every pair of tokens. That grid of scores is where attention begins.

## [6:50] Functions: machines for numbers

So far we have organized numbers. Now we transform them. A function is a machine: one number goes
in, and exactly one number comes out. This machine squares its input. We write f(x) = x². Put in 3,
and out comes 9. To see everything a function does at once, we draw its graph. Each input, along the
bottom, is paired with its output, up the side. Join all those points, and we get a curve. The shape
of the curve is the behaviour of the function. A neural network is one enormous function, built by
chaining small ones together.

## [7:28] Exponents, e, and logarithms

First, exponents. 2³ means 2 × 2 × 2, which is 8. The small raised number counts how many times to
multiply. One base appears everywhere in this subject: a number called e, roughly 2.718. It is
chosen because it makes the calculus especially clean. Raise e to the power x, and we get the
exponential function, eˣ. Its output is always positive, and it grows faster and faster. e⁰ is 1. e²
is about 7.4. And for a negative input, e⁻¹ is about 0.37: small, but still positive. In episode
five, a function called softmax will use eˣ to turn any score, positive or negative, into a positive
number. The logarithm runs the machine backwards. The natural logarithm, written ln, asks: e to what
power gives this number? e² is 7.389, so ln 7.389 is 2. Each function undoes the other. And
logarithms tame tiny numbers. A probability of one in a thousand has a logarithm of about −6.9. One
in a million: −13.8. One in a billion: −20.7. The probability shrinks a thousandfold each time, yet
the logarithm only steps down by about seven. In episode five, the loss of a language model is built
on exactly this.

## [9:06] Derivatives: how sensitive is the output?

Now the idea that makes learning possible. To improve a network, we must know: if I turn this dial a
little, how much does the output change? The tool for exactly that question is called the
derivative. Take the squaring function, f(x) = x², and stand at x = 3. The output is 9. Now nudge
the input by 0.001, to 3.001. The output becomes about 9.006. The input moved by 0.001. The output
moved by 0.006: six times as much. So the derivative of f at x = 3 is 6. On the graph, the
derivative is a slope: the steepness of the straight line that just touches the curve at that point.
That line is called the tangent. Slide the point along, and the slope changes. On the right it is
positive: the curve is climbing. On the left it is negative: the curve is falling. And at the very
bottom, the slope is exactly zero. For x², there is a simple rule: the slope at any point is 2x. We
write df/dx = 2x: the change in f per unit change in x. Where does 2x come from? Nudge x by a small
amount, h. The output changes by 2xh + h². Divide by h, and we get 2x + h. As the nudge shrinks
towards nothing, that leftover h disappears, and only 2x remains.

## [10:42] Partial derivatives and the gradient

A network's output depends on many inputs, not just one. So take a function with two inputs: f(x, y)
= x · y. With x = 3 and y = 2, the output is 6. Now ask the sensitivity question for one input at a
time. Hold y still, and nudge only x, by 0.001. The output rises by 0.002: twice the nudge. That is
the partial derivative of f with respect to x. It is written with a curly d: ∂f/∂x. Here, it equals
2. Now hold x still, and nudge y instead. The output rises by 0.003. So ∂f/∂y = 3. Notice the
pattern. For a product, the sensitivity to one input is the value of the other. We will lean on that
in episode six. Collect all the partial derivatives into one vector, and we have the gradient: one
sensitivity for every input. For a language model, the inputs we adjust are the parameters. So its
gradient holds billions of numbers: one for every dial.

## [11:53] The chain rule

One more idea from calculus, and deep learning is built on it. What happens when one function feeds
into another? Here are two machines in a row. The first doubles its input: u = 2x. The second
squares what it receives: y = u². Start with x = 3. The first machine gives u = 6. The second gives
y = 36. How sensitive is the final output to the first input? Let's follow a nudge through the
chain. Nudge x by 0.001. The first machine doubles everything, so u moves by 0.002. The second
machine's sensitivity is 2u, which is 12 here. So y moves by 12 times 0.002: about 0.024.
Altogether, the nudge was multiplied by two, and then by twelve: twenty-four times in total. That is
the chain rule: dy/dx = dy/du × du/dx. Along a chain, sensitivities multiply. A neural network is a
long chain of functions. In episode six, backpropagation will be this same rule, applied link by
link, from the output back to every dial.

## [13:11] Probability

The output of a language model is a set of probabilities. Let's say precisely what those are. A
probability is a number between zero and one that says how likely something is. Zero means
impossible. One means certain. A fair coin landing heads: one half. List every possible outcome with
its probability, and we have a probability distribution. It obeys one firm rule: the probabilities
add up to exactly one. Here is the example from episode one: the next token after "the cat sat on
the". The numbers are illustrative, not taken from a real model. Mat: 0.638. Floor: 0.212. Sofa:
0.105. Roof: 0.035. Moon: 0.010. Line them up end to end, and they fill the whole range from zero to
one. A real model does this over its entire vocabulary. GPT-2 assigns a probability to each of
50,257 tokens, every time it predicts.

## [14:20] Optimization: walking downhill

One idea remains, and it ties the others together. Optimization means finding the input that makes a
function's output as small as possible. Picture yourself on a hillside in thick fog. You cannot see
the valley, but you can feel the slope under your feet. So you step downhill, and feel again. The
derivative is that slope. Let's try it on f(x) = x², starting at x = 4. The slope there is 2x, which
is 8: uphill to the right. So we step left. The rule: new x = x − step size × slope. With a step
size of 0.25, we move from 4 to 2. Again. The slope is now 4, so we move to 1. Then to 0.5. Then to
0.25. The steps shrink as the ground flattens, and we settle at the bottom, where the slope is zero.
This procedure is called gradient descent. Notice that it never needs to see the whole curve: it
only uses the slope where it stands. Training a language model is exactly this. The function is the
loss, and the inputs are billions of parameters. That is episode seven.

## [15:35] The toolkit

That is the whole toolkit. Here is the job each tool will do. Vectors and matrices hold the tokens
and the dials. Dot products and matrix multiplication do the computing: in every neuron, every
layer, and every attention score. The exponential and the logarithm turn scores into probabilities,
and probabilities into a loss. Derivatives and the chain rule say how each dial should change. And
optimization uses them to walk downhill, one step at a time. Everything in the rest of this course
is built from these few ideas, applied at enormous scale.

## [16:14] Recap

Let's recap, with five key takeaways. One. Vectors, matrices and tensors are ordered collections of
numbers; shape says how they are arranged. Two. The dot product multiplies matching entries and adds
them up: one number for how well two vectors align. Three. Matrix multiplication is a dot product
for every row and column pair; inner dimensions must match. Four. The exponential makes any score
positive; the logarithm tames tiny probabilities; a distribution sums to one. Five. A derivative
measures sensitivity; along a chain, sensitivities multiply; stepping downhill finds a minimum.

## [16:58] Review questions

Here are five questions to check your understanding. Pause, and work each one out. What is the dot
product of the vectors [1, 2, 3] and [2, 0, −1]? A 4 × 3 matrix multiplies a vector. How many
entries must the vector have, and how many does the result have? What question does the natural
logarithm of a number answer? For f(x) = x², what is the derivative at x = 5, and what does that
number mean? Two machines in a chain have sensitivities 3 and 5. How sensitive is the final output
to the first input?

## [17:38] Exercises

And two exercises. First: by hand, multiply a small matrix by a vector, and compute one dot product.
The numbers are on screen. Then check your answers with the Python program for this episode. Second:
in that same program, find the gradient descent loop. Change the step size from 0.25 to 0.1, and
then to 1.1. Watch what happens, and try to explain why.

## [18:09] Next episode

In the next episode, we put these tools to work for the first time. We build a single artificial
neuron, compute it by hand, and connect neurons into layers. I'll see you there.

