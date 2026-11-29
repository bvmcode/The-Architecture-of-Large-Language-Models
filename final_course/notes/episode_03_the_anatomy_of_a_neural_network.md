# Episode 3: The Anatomy of a Neural Network

*Module 2 · Neural networks from the ground up*

> One neuron, computed by hand — then wired into layers

## Learning objectives

- Explain how an artificial neuron differs from a biological one, and why the analogy is only loose.
- Name the parts of a neuron: inputs (features), weights, bias, weighted sum and activation function.
- Write the weighted sum z = w · x + b and say what every symbol means.
- Describe what the sigmoid function does to a number.
- Compute a neuron's output by hand, and predict how it changes when a weight or the bias changes.
- Describe input, hidden and output layers, and what makes a layer fully connected.
- Count the parameters of a fully connected network.
- Distinguish parameters (learned from data) from hyperparameters (chosen by people).

## Five key takeaways

1. A neuron is a small formula, loosely inspired by biology: a weighted sum, then an activation function.
2. The weighted sum is z = w · x + b: each input times its weight, added up, plus the bias.
3. The activation function turns z into the output, a = f(z). The sigmoid squashes any number into the range 0 to 1.
4. In a fully connected layer, every neuron receives every output of the layer before it.
5. Weights and biases are parameters, learned from data. Layer and neuron counts are hyperparameters, chosen by people.

## Review questions

1. **What two steps does every artificial neuron perform?**

   <details><summary>Answer</summary>

   First the weighted sum, z = w · x + b: each input is multiplied by its weight, the products are added, and the bias is added. Then the activation function is applied to z, giving the neuron's output a = f(z).

   </details>

2. **A neuron has inputs 3 and 1, weights 0.5 and −1, and bias 0.5. What is its weighted sum z?**

   <details><summary>Answer</summary>

   z = 0.5 × 3 + (−1) × 1 + 0.5 = 1.5 − 1 + 0.5 = 1.0. (With a sigmoid activation its output would be σ(1.0) = 0.731 — the same as the worked example, because z is the same.)

   </details>

3. **What does the bias do, and how is it different from a weight?**

   <details><summary>Answer</summary>

   The bias is a number added to the weighted sum regardless of the inputs; it shifts z up or down, making the neuron easier or harder to activate. A weight multiplies one particular input and sets how strongly, and in which direction, that input counts. A neuron has one weight per input but only one bias.

   </details>

4. **How many parameters does a fully connected network with 4 inputs, 3 hidden neurons and 2 outputs have?**

   <details><summary>Answer</summary>

   First layer: 4 × 3 = 12 weights plus 3 biases = 15. Second layer: 3 × 2 = 6 weights plus 2 biases = 8. Total: 23 parameters.

   </details>

5. **Is the number of hidden layers a parameter or a hyperparameter, and why?**

   <details><summary>Answer</summary>

   A hyperparameter. It is chosen by people before training starts and is not adjusted by training. Parameters are the weights and biases, whose values are learned from data.

   </details>

## Exercises

1. By hand: keep the neuron's weights w = [0.8, 0.2] and bias b = −0.2, but change the inputs to x = [2, −1]. Compute the weighted sum z, then the activation a = σ(z). The episode's Python program prints the answer.
2. Run python_demos/ep03_single_neuron.py. Then change the list of layer sizes passed to count_parameters, and predict the parameter count before the program prints it.

## New terms in this episode

| Term | Meaning |
|---|---|
| **Neuron (biological)** | A nerve cell. It receives signals through dendrites, combines them in the cell body, and may send a signal onward along its axon. |
| **Artificial neuron** | A small formula: a weighted sum of its inputs plus a bias, passed through an activation function. Only loosely inspired by biological neurons. |
| **Input (feature)** | A number fed into a neuron or network; one measurable piece of evidence. |
| **Weight** | A learnable number that multiplies one input, setting how strongly and in which direction (positive or negative) that input counts. |
| **Bias** | A learnable number added to the weighted sum regardless of the inputs; it shifts how easily the neuron activates. |
| **Weighted sum (pre-activation), z** | z = w · x + b: each input times its weight, added together, plus the bias. |
| **Activation function** | The function f applied to the weighted sum z to produce the neuron's output. |
| **Activation, a** | The output of a neuron: a = f(z). |
| **Sigmoid, σ** | The activation function σ(z) = 1 / (1 + e^(−z)); it squashes any number into the range 0 to 1. |
| **Layer** | A group of neurons that all receive the same inputs and compute their outputs side by side. |
| **Input layer** | The first layer of a network; it performs no computation and simply holds the input values. |
| **Hidden layer** | A layer between the input and the output; its values are not seen directly from outside the network. |
| **Output layer** | The last layer; its activations are the network's answer. |
| **Fully connected (dense) layer** | A layer in which every neuron receives the output of every neuron in the previous layer. It has inputs × outputs weights and one bias per output. |
| **Hyperparameter** | A setting chosen by people before training — such as the number of layers, the number of neurons per layer, the activation function or the learning rate — as opposed to a parameter, which is learned. |
| **Feed-forward network** | The fully connected network inside every transformer layer; in GPT-2 small it has 3,072 hidden neurons. |

## References

- McCulloch & Pitts (1943), "A logical calculus of the ideas immanent in nervous activity" — the first mathematical model of a neuron.
- Rosenblatt (1958), "The perceptron: a probabilistic model for information storage and organization in the brain" — a trainable artificial neuron.
- Goodfellow, Bengio & Courville (2016), "Deep Learning", chapter 6 — feed-forward networks, hidden units, activation functions.
- Azevedo et al. (2009), "Equal numbers of neuronal and nonneuronal cells make the human brain an isometrically scaled-up primate brain", Journal of Comparative Neurology 513(5) — about 86 billion neurons in the human brain.
- Zeiler & Fergus (2014), "Visualizing and Understanding Convolutional Networks" (arXiv:1311.2901) — early layers of image networks respond to edges, later layers to parts and objects.
- Radford et al. (2019), "Language Models are Unsupervised Multitask Learners" — GPT-2 (small version: 12 layers, feed-forward width 3,072, about 124M parameters).
- PyTorch documentation, torch.nn.Linear — the fully connected layer used to check the parameter counts.

Full citations: [`references/bibliography.md`](../../references/bibliography.md)

## Code for this episode

- [`code/ep03_single_neuron.py`](code/ep03_single_neuron.py)

## Next episode

**Forward Propagation: How a Neural Network Processes Information** — We send numbers through a whole network, neuron by neuron — and discover that an entire layer is one matrix multiplication.
