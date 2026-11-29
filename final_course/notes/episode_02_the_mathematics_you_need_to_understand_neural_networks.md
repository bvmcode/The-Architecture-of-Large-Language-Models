# Episode 2: The Mathematics You Need to Understand Neural Networks

*Module 1 · Understanding what an LLM actually is*

> Vectors, matrices, derivatives and probability — only the parts we will use

## Learning objectives

- Tell scalars, vectors, matrices and tensors apart, and read the shape of each.
- Add and scale vectors, and compute a dot product by hand and explain it as a similarity score.
- Multiply a matrix by a vector and by another matrix, row by column, and apply the shape rule.
- Explain what the transpose does and why the attention formula needs it.
- Describe a function as a machine, and say what the exponential and the natural logarithm do.
- Explain a derivative as slope and as sensitivity, and compute one with a numerical nudge.
- Explain partial derivatives, the gradient, and the chain rule on a worked example.
- Describe a probability distribution, and how stepping downhill along the slope minimises a function.

## Five key takeaways

1. Vectors, matrices and tensors are ordered collections of numbers; shape says how they are arranged.
2. The dot product multiplies matching entries and adds them up: one number for how well two vectors align.
3. Matrix multiplication is a dot product for every row and column pair; inner dimensions must match.
4. The exponential makes any score positive; the logarithm tames tiny probabilities; a distribution sums to one.
5. A derivative measures sensitivity; along a chain, sensitivities multiply; stepping downhill finds a minimum.

## Review questions

1. **What is the dot product of the vectors [1, 2, 3] and [2, 0, −1]?**

   <details><summary>Answer</summary>

   Multiply matching entries and add: 1×2 + 2×0 + 3×(−1) = 2 + 0 − 3 = −1.

   </details>

2. **A 4 × 3 matrix multiplies a vector. How many entries must the vector have, and how many does the result have?**

   <details><summary>Answer</summary>

   The vector must have 3 entries, to match the 3 columns of the matrix. The result has 4 entries: one dot product per row.

   </details>

3. **What question does the natural logarithm of a number answer?**

   <details><summary>Answer</summary>

   "e to what power gives this number?" It undoes the exponential: since e² ≈ 7.389, ln 7.389 = 2.

   </details>

4. **For f(x) = x², what is the derivative at x = 5, and what does that number mean?**

   <details><summary>Answer</summary>

   df/dx = 2x = 10. Near x = 5, a small change in the input changes the output about ten times as much; on the graph, the tangent line there has slope 10.

   </details>

5. **Two machines in a chain have sensitivities 3 and 5. How sensitive is the final output to the first input?**

   <details><summary>Answer</summary>

   By the chain rule, sensitivities along a chain multiply: 3 × 5 = 15.

   </details>

## Exercises

1. By hand, multiply the matrix [[1, 2], [3, 4]] by the vector [1, −1], and compute the dot product of [1, 2, 3] with [4, 5, 6]. Then check both answers with PyTorch or NumPy, following python_demos/ep02_math_foundations.py.
2. Run python_demos/ep02_math_foundations.py and find the gradient-descent loop at the end. Change the step size from 0.25 to 0.1, and then to 1.1. Describe what happens to x in each case, and try to explain why.

## New terms in this episode

| Term | Meaning |
|---|---|
| **Scalar** | A single number. |
| **Vector** | An ordered list of numbers. A vector with n numbers has n dimensions. |
| **Matrix** | Numbers arranged in a grid of rows and columns. |
| **Tensor** | The general word for a block of numbers with any number of directions (axes): a scalar has 0, a vector 1, a matrix 2. |
| **Shape** | How many numbers a tensor has along each direction, e.g. 2 × 3 for a matrix with 2 rows and 3 columns. |
| **Dot product** | Multiply the matching entries of two equal-length vectors and add the results. One number that is large and positive when the vectors point the same way, zero at a right angle, negative when they point opposite ways. |
| **Matrix multiplication** | Entry (i, j) of the product AB is the dot product of row i of A with column j of B. Defined only when A has as many columns as B has rows. |
| **Transpose** | The matrix flipped over its diagonal, so rows become columns; written with a raised T, as in Kᵀ. |
| **Function** | A rule that turns each input into exactly one output; pictured as a machine, or as a graph. |
| **Exponent** | The small raised number in an expression such as 2³; it counts how many times the base is multiplied by itself. |
| **e** | A mathematical constant, about 2.718, used as the base of the exponential function because it makes calculus simple. |
| **Exponential function** | The function eˣ. Its output is always positive and grows faster and faster as x increases. |
| **Natural logarithm (ln)** | The function that undoes the exponential: ln x is the power to which e must be raised to give x. |
| **Derivative** | How much a function's output changes per small change in its input; on a graph, the slope of the tangent line. Written df/dx. |
| **Tangent** | The straight line that just touches a curve at a point and has the same steepness there. |
| **Partial derivative** | The derivative of a function of several inputs with respect to one of them, with the others held still. Written ∂f/∂x. |
| **Gradient** | The vector of all partial derivatives of a function: one sensitivity per input. |
| **Chain rule** | When one function feeds into another, the overall derivative is the product of the individual derivatives: dy/dx = dy/du × du/dx. |
| **Probability** | A number between 0 (impossible) and 1 (certain) that says how likely something is. |
| **Probability distribution** | A probability for every possible outcome; together they add up to exactly 1. |
| **Optimization** | Finding the input that makes a function's output as small (or as large) as possible. |
| **Gradient descent** | Optimization by repeatedly taking a small step against the slope: new x = x − step size × slope. |

## References

- Goodfellow, Bengio & Courville (2016), "Deep Learning", MIT Press, chapters 2–4 — linear algebra, probability, and gradient-based optimization.
- Vaswani et al. (2017), "Attention Is All You Need" — the attention formula softmax(QKᵀ / √d_k)V previewed in the transpose scene.
- Radford et al. (2019), "Language Models are Unsupervised Multitask Learners" — GPT-2 small: 768-dimensional token vectors, 50,257-token vocabulary.
- Baydin, Pearlmutter, Radul & Siskind (2018), "Automatic Differentiation in Machine Learning: a Survey" — numerical versus automatic derivatives, and the chain rule.
- PyTorch documentation, https://pytorch.org/docs/stable/ — tensors, torch.dot, torch.matmul and autograd, as used in the demo code.

Full citations: [`references/bibliography.md`](../../references/bibliography.md)

## Code for this episode

- [`code/ep02_math_foundations.py`](code/ep02_math_foundations.py)

## Next episode

**The Anatomy of a Neural Network** — Inputs, weights, a bias and an activation: we compute a single artificial neuron by hand, then connect neurons into layers.
