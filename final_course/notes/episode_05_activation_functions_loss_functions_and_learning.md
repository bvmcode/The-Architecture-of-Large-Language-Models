# Episode 5: Activation Functions, Loss Functions, and Learning

*Module 2 · Neural networks from the ground up*

> How a network bends, how it scores its own mistakes, and what learning has to do

## Learning objectives

- Show, algebraically and with numbers, that stacked linear layers without an activation function collapse into a single linear layer.
- Explain how nonlinear activations let a network bend, and how many bends add up to approximate a curve.
- State the formula, shape, output range and typical use of the linear, sigmoid, tanh, ReLU and GELU activation functions.
- Explain what logits are and compute softmax by hand: exponentiate, then divide by the total.
- Explain what a loss function is and why training needs a single number to minimise.
- Compute the squared-error loss for TinyNet and the cross-entropy loss for the next-token example.
- Explain why cross-entropy, L = −ln p(correct token), is the training loss of language models.
- Describe learning as changing the weights so that the loss gets smaller.

## Five key takeaways

1. Without a nonlinear activation function, any stack of linear layers collapses into one linear layer.
2. Sigmoid and tanh squash and saturate; ReLU is a hinge; GELU is a smooth ReLU, used in GPT-style transformers.
3. Softmax turns logits into probabilities: exponentiate each one, then divide by the total.
4. A loss function reduces a prediction's error to one number; mean squared error suits quantities.
5. Language models use cross-entropy, minus the log of the probability given to the correct token; learning means making that loss smaller.

## Review questions

1. **What happens to a network of linear layers if every activation function is removed?**

   <details><summary>Answer</summary>

   It collapses into a single linear layer. W⁽²⁾(W⁽¹⁾x + b⁽¹⁾) + b⁽²⁾ = (W⁽²⁾W⁽¹⁾)x + (W⁽²⁾b⁽¹⁾ + b⁽²⁾): one weight matrix and one bias. However many layers are stacked, the network can only compute a straight-line (linear) function of its input.

   </details>

2. **What are the output ranges of sigmoid, tanh and ReLU, and what does it mean for a neuron to saturate?**

   <details><summary>Answer</summary>

   Sigmoid: between 0 and 1. Tanh: between −1 and 1. ReLU: from 0 upwards without limit. A neuron saturates when its input lies on a flat part of the curve (far from zero for sigmoid and tanh), where the slope is almost zero, so changing the input barely changes the output.

   </details>

3. **What are the two steps of softmax, and what two properties do its outputs have?**

   <details><summary>Answer</summary>

   Step 1: exponentiate every logit (e to the power of the logit), which makes everything positive and stretches the gaps. Step 2: divide each result by the sum of all of them. The outputs are each between 0 and 1, and they add up to exactly 1 — a probability distribution.

   </details>

4. **Why does squared error square the gap, and why does this course put a factor of one half in front?**

   <details><summary>Answer</summary>

   Squaring makes every error positive, so misses in opposite directions cannot cancel, and it penalises large misses much more than small ones. The ½ is only a convenience: when we differentiate ½(ŷ − y)² in Episode 6, the 2 from the square cancels the ½ and leaves simply (ŷ − y).

   </details>

5. **A model gives the correct next token a probability of 0.5. What is its cross-entropy loss?**

   <details><summary>Answer</summary>

   L = −ln 0.5 = ln 2 ≈ 0.693. (At a probability of 1 the loss would be −ln 1 = 0: a perfect prediction costs nothing.)

   </details>

## Exercises

1. By hand, with a calculator: take the three logits 2, 1 and 0. Compute the softmax probabilities, and check that they add up to 1. Then compute the cross-entropy loss if the first token is the correct one, and again if the last one is. The demo program prints the answers at the end.
2. Run python_demos/ep05_activations_and_losses.py. Then, in TinyNet's forward pass, replace the sigmoid with ReLU. Before you run it, predict what will happen to the prediction ŷ and to the loss, and why. (Then try no activation at all.)

## New terms in this episode

| Term | Meaning |
|---|---|
| **Linear function** | A function that only multiplies its input by constants and adds constants; its graph is a straight line (or a flat plane in more dimensions). |
| **Activation function (nonlinearity)** | A simple non-straight function applied to each neuron's weighted sum, a = f(z). It is what lets a network compute more than a single linear layer could. |
| **Identity (linear) activation** | f(z) = z: the weighted sum is passed on unchanged. Used for output layers that must produce an unrestricted number. |
| **Sigmoid** | σ(z) = 1 / (1 + e^(−z)). An S-shaped activation that squashes any number into the range 0 to 1. |
| **Tanh (hyperbolic tangent)** | tanh(z) = (e^z − e^(−z)) / (e^z + e^(−z)). An S-shaped activation with outputs between −1 and 1, centred on zero. |
| **Saturation** | The state of a neuron whose input lies on a flat part of its activation curve, where the slope is nearly zero and changes in the input barely change the output. |
| **ReLU (rectified linear unit)** | ReLU(z) = max(0, z): zero for negative inputs, the input itself for positive inputs. A single hinge. |
| **GELU (Gaussian error linear unit)** | GELU(z) = z·Φ(z), where Φ is the standard normal cumulative distribution. A smooth version of ReLU; the activation used in GPT-2 and many other transformers. |
| **Standard normal cumulative distribution, Φ(z)** | The area under the standard bell curve to the left of z. It rises smoothly from 0 to 1, with Φ(0) = 0.5. |
| **Logits** | The raw, unnormalised scores produced by a network's final linear layer — one per possible output (one per vocabulary token in a language model). |
| **Softmax** | The function that turns logits into probabilities: pᵢ = e^(zᵢ) / Σⱼ e^(zⱼ). Exponentiate every logit, then divide by the total. |
| **Loss function** | A rule that compares a prediction with the correct answer and returns one number, the loss L; lower is better, and training tries to minimise it. |
| **Squared error** | (ŷ − y)²: the gap between prediction and target, squared. This course uses L = ½(ŷ − y)² for a single example. |
| **Mean squared error (MSE)** | The average of the squared errors over a set of examples: (1/n) Σ (ŷᵢ − yᵢ)². The standard loss for predicting quantities. |
| **Cross-entropy loss** | L = −ln p(correct): minus the natural logarithm of the probability the model assigned to the correct class or token. The training loss of language models. |
| **Classification** | A task in which the model must choose one option from a fixed set, such as the next token from the vocabulary. |

## References

- Goodfellow, Bengio & Courville (2016), "Deep Learning", chapter 6 — why hidden units need nonlinear activations; output units, softmax and cross-entropy (sections 6.2–6.3).
- Cybenko (1989), "Approximation by superpositions of a sigmoidal function", and Hornik, Stinchcombe & White (1989), "Multilayer feedforward networks are universal approximators" — networks with one hidden layer of nonlinear units can approximate continuous functions arbitrarily well.
- Nair & Hinton (2010), "Rectified Linear Units Improve Restricted Boltzmann Machines", and Glorot, Bordes & Bengio (2011), "Deep Sparse Rectifier Neural Networks" — ReLU as a hidden activation.
- Hendrycks & Gimpel (2016), "Gaussian Error Linear Units (GELUs)", arXiv:1606.08415 — the definition GELU(z) = z·Φ(z).
- Radford et al. (2019), "Language Models are Unsupervised Multitask Learners" — GPT-2 (GELU activations; 50,257-token vocabulary).
- PyTorch documentation — torch.sigmoid, torch.tanh, torch.relu, torch.nn.functional.gelu, torch.softmax, torch.nn.functional.mse_loss, torch.nn.functional.cross_entropy (which takes logits and applies the softmax internally).

Full citations: [`references/bibliography.md`](../../references/bibliography.md)

## Code for this episode

- [`code/ep05_activations_and_losses.py`](code/ep05_activations_and_losses.py)

## Next episode

**Backpropagation: How Neural Networks Learn** — We send the loss backwards through TinyNet, and use the chain rule to find out exactly how much each weight is to blame.
