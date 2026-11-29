# Episode 4: Forward Propagation: How a Neural Network Processes Information

*Module 2 · Neural networks from the ground up*

> One input, followed through every neuron, with every calculation on screen

## Learning objectives

- Explain how an input enters a network and how each neuron turns the values it receives into one output.
- Compute a complete forward pass through a small network by hand: weighted sums, biases and activations.
- Write a whole layer as the matrix equation z = Wx + b followed by a = f(z), and explain why each row of W is one neuron.
- State the shape of every matrix and vector in a network, and the rule that a layer with n inputs and m outputs has an m × n weight matrix.
- Extend the forward pass to any number of layers, and to batches of inputs.
- Reproduce the hand calculation in PyTorch, by hand with tensors and with torch.nn.Linear.
- Distinguish the prediction ŷ from the target y.

## Five key takeaways

1. Forward propagation computes a network's output layer by layer: each layer's outputs become the next layer's inputs.
2. Every neuron does two things: a weighted sum of its inputs plus a bias, then an activation function.
3. A whole layer is one matrix equation, z = Wx + b, then a = f(z). Each row of W holds one neuron's weights.
4. A layer with n inputs and m outputs has a weight matrix of shape m × n.
5. TinyNet turns the input (1, 2) into the prediction ŷ = 1.058. An LLM's forward pass is the same idea at enormous scale.

## Review questions

1. **In a forward pass, what does a neuron do with the values it receives?**

   <details><summary>Answer</summary>

   It multiplies each incoming value by the weight on that connection, adds the products together with its bias to get the weighted sum z, and then applies its activation function to get its activation a = f(z). (A linear neuron skips the last step: its output is z.)

   </details>

2. **In the weight matrix W of a layer, what does one row hold?**

   <details><summary>Answer</summary>

   The weights of one neuron of that layer: one entry for each input the neuron receives. So the matrix–vector product Wx computes every neuron's dot product at once, one per row.

   </details>

3. **A layer has 5 inputs and 3 neurons. What are the shapes of its weight matrix and its bias?**

   <details><summary>Answer</summary>

   The weight matrix is 3 × 5 (outputs × inputs: three rows, one per neuron, each with five weights). The bias is 3 × 1, one entry per neuron. That is 15 + 3 = 18 parameters.

   </details>

4. **Why does TinyNet's output neuron see 0.5 and 0.731, rather than 1 and 2?**

   <details><summary>Answer</summary>

   Because the outputs of one layer are the inputs of the next. The output neuron is connected only to the hidden layer, so it receives the hidden activations a = (0.5, 0.731); the original input reaches it only through them.

   </details>

5. **What is the difference between ŷ and y?**

   <details><summary>Answer</summary>

   ŷ (y-hat) is the network's prediction, the result of the forward pass: here 1.058. y is the target, the correct answer supplied with the training example: here 2. The gap between them is what the loss will measure in the next episode.

   </details>

## Exercises

1. Change TinyNet's input to x = (2, 1) and compute the forward pass by hand: both weighted sums, both activations, and ŷ. To check your work: z = (0.8, 1.6), a ≈ (0.690, 0.832) and ŷ ≈ 1.263.
2. Run python_demos/ep04_forward_propagation.py. Then give the hidden layer a third neuron, with any weights you like. Before running it again, write down the new shapes of W1, b1 and W2. Which shapes had to change?

## New terms in this episode

| Term | Meaning |
|---|---|
| **Forward propagation (forward pass)** | Computing a network's output from its input, one layer after another, from the input layer to the output layer. |
| **TinyNet** | The course's small running example: 2 inputs, 2 sigmoid hidden neurons and 1 linear output neuron, with 9 parameters. |
| **Weight matrix (W)** | All the weights of one layer arranged in a grid: one row per neuron, one column per input, so its shape is outputs × inputs. |
| **Bias vector (b)** | The biases of one layer stacked into a column, one entry per neuron. |
| **Pre-activation (z)** | The vector of weighted sums of a layer, z = Wx + b, before the activation function is applied. |
| **Activation vector (a)** | The outputs of a layer, a = f(z): the activation function applied to each entry of z separately. |
| **Layer index, e.g. W⁽¹⁾** | A superscript in brackets names the layer a quantity belongs to; it is not a power. a⁽⁰⁾ is the input x. |
| **Linear neuron (linear output)** | A neuron with no activation function: its output is its weighted sum. |
| **Prediction (ŷ, "y-hat")** | The output the network produces for an input. |
| **Target (y)** | The correct output for an input, known from the training data. |
| **Composition of functions** | Feeding the output of one function into the next. A deep network is a composition of its layers. |
| **Batch** | A group of inputs stacked into one matrix and processed together in a single forward pass. |
| **torch.nn.Linear** | PyTorch's fully connected layer: it stores a weight matrix of shape outputs × inputs and a bias, and computes Wx + b. |
| **Feed-forward network (in a transformer)** | The part of every transformer block that applies Wx + b, an activation function, and a second Wx + b to each token's vector. |

## References

- Goodfellow, Bengio & Courville (2016), "Deep Learning", chapter 6 (Deep Feedforward Networks) — forward propagation, layers as matrix operations, composition of functions. https://www.deeplearningbook.org
- Rumelhart, Hinton & Williams (1986), "Learning representations by back-propagating errors", Nature 323 — the forward pass and backward pass of a multi-layer network.
- PyTorch documentation, torch.nn.Linear — applies y = xAᵀ + b; the weight has shape (out_features, in_features). https://pytorch.org/docs/stable/generated/torch.nn.Linear.html
- Vaswani et al. (2017), "Attention Is All You Need", section 3.3 — the position-wise feed-forward network: two linear transformations with an activation in between.
- Radford et al. (2019), "Language Models are Unsupervised Multitask Learners" — GPT-2; the small model has d_model = 768, and its feed-forward width, 4 × 768 = 3,072, is given in the released model configuration.

Full citations: [`references/bibliography.md`](../../references/bibliography.md)

## Code for this episode

- [`code/ep04_forward_propagation.ipynb`](code/ep04_forward_propagation.ipynb)
- [`code/ep04_forward_propagation.py`](code/ep04_forward_propagation.py)

## Next episode

**Activation Functions, Loss Functions, and Learning** — Why the activation step cannot be left out, and how a single number, the loss, measures exactly how wrong a prediction is.
