# Episode 6: Backpropagation: How Neural Networks Learn

*Module 2 · Neural networks from the ground up*

> The chain rule, worked number by number, from the loss back to every weight

## Learning objectives

- Explain why an untrained network predicts badly, and view the loss as a function of every parameter.
- State the credit assignment problem and measure one weight's influence on the loss by nudging it.
- Say what a partial derivative ∂L/∂w and a gradient are, and what their sign and size mean.
- Draw a forward pass as a computational graph of elementary operations with local derivatives.
- Apply the chain rule from the loss back to every weight and bias of TinyNet, with numbers, including the sigmoid derivative σ′(z) = σ(z)(1 − σ(z)).
- Recognise the layer pattern: weight gradient = gradient arriving from the right × the layer's input from the forward pass.
- Apply the update rule w ← w − η·∂L/∂w and explain why the gradient is subtracted.
- Describe how PyTorch's automatic differentiation records a graph and computes the same gradients with loss.backward().

## Five key takeaways

1. A gradient, ∂L/∂w, is how much the loss changes per unit of change in a parameter: sign is direction, size is sensitivity.
2. A network is a graph of simple operations; the chain rule multiplies local derivatives along each path.
3. Backpropagation gets every gradient from one forward pass and one backward pass, reusing the forward values.
4. To learn, subtract the learning rate times the gradient, because the gradient points uphill.
5. PyTorch applies the same chain rule automatically, and LLMs are trained in exactly this way.

## Review questions

1. **In words, what does the partial derivative of the loss with respect to a weight tell you?**

   <details><summary>Answer</summary>

   How much the loss changes per unit of (tiny) change in that one weight, with every other parameter held fixed. Its sign says whether increasing the weight raises or lowers the loss; its size says how sensitive the loss is to that weight.

   </details>

2. **In TinyNet, why is the gradient of an output weight equal to the error times a hidden activation?**

   <details><summary>Answer</summary>

   By the chain rule, ∂L/∂w₁ = ∂L/∂ŷ · ∂ŷ/∂w₁. The first factor is the error ŷ − y (the derivative of ½(ŷ − y)²). Because ŷ = w₁a₁ + w₂a₂ + b, the second factor is a₁, the activation that the weight multiplies. So ∂L/∂w₁ = (ŷ − y)·a₁ = −0.942 × 0.5 = −0.471.

   </details>

3. **The sigmoid's derivative is σ(z)(1 − σ(z)). What is its largest possible value, and where does it occur?**

   <details><summary>Answer</summary>

   0.25, at z = 0, where σ(z) = 0.5 and so σ′ = 0.5 × 0.5. Away from zero the sigmoid flattens and its derivative falls toward 0, which is why a gradient passing backward through a sigmoid shrinks to a quarter of its size or less.

   </details>

4. **Why do we subtract the gradient instead of adding it?**

   <details><summary>Answer</summary>

   The gradient is the slope of the loss: it says how the loss changes if the parameter is increased, so moving in the direction of the gradient increases the loss. To reduce the loss we move the opposite way: w ← w − η·∂L/∂w, where the learning rate η sets the size of the step.

   </details>

5. **What does PyTorch record during the forward pass, and what does loss.backward() do with it?**

   <details><summary>Answer</summary>

   For tensors created with requires_grad=True, PyTorch records every operation applied to them in a computational graph. loss.backward() walks that graph in reverse from the loss, multiplying local derivatives according to the chain rule, and stores ∂L/∂(parameter) in each parameter's .grad field.

   </details>

## Exercises

1. By hand, compute the gradient of the loss with respect to w₂₁, the weight from the first input to the second hidden neuron, as a product of four local derivatives: ∂L/∂ŷ · ∂ŷ/∂a₂ · ∂a₂/∂z₂ · ∂z₂/∂w₂₁. You should get −0.167.
2. Run python_demos/ep06_backprop_manual_vs_autograd.py. Then change the target y from 2 to 0.5 and, before you run it again, predict the sign of every gradient. Check that nudging, the hand calculation and PyTorch still agree. (The canonical-value asserts near the end are only for y = 2; remove them for this experiment.)

## New terms in this episode

| Term | Meaning |
|---|---|
| **Backpropagation** | The algorithm that computes the gradient of the loss with respect to every parameter by applying the chain rule backward through the network, from the loss to the inputs, reusing the values of the forward pass. |
| **Credit assignment problem** | The problem of working out how much each parameter of a network contributed to the error in its output. |
| **Partial derivative (∂L/∂w)** | How much L changes per unit of tiny change in w while everything else is held fixed. |
| **Gradient** | The partial derivative of the loss with respect to a parameter; also the list of these partial derivatives for all parameters. |
| **Numerical gradient** | A gradient estimated by nudging a parameter slightly, rerunning the forward pass and dividing the change in the loss by the size of the nudge. Simple, but needs extra forward passes for every parameter. |
| **Computational graph** | A diagram of a calculation in which every node is one elementary operation and every arrow carries a value from one operation to the next. |
| **Local derivative** | The derivative of a single operation's output with respect to one of its inputs. |
| **Forward pass / backward pass** | The forward pass computes and stores every value from input to loss; the backward pass carries gradients from the loss back to every parameter. |
| **Sigmoid derivative** | σ′(z) = σ(z)(1 − σ(z)); at most 0.25, reached at z = 0. |
| **Learning rate (η)** | A small positive number, chosen by people, that sets how large a step each update takes. |
| **Update rule** | w ← w − η·∂L/∂w: move each parameter a small step against its gradient. |
| **Automatic differentiation (autograd)** | Software that records the operations of a calculation and applies the chain rule to them mechanically to produce exact gradients. |
| **One-hot vector** | A list with a 1 in the position of the correct class (token) and 0 everywhere else. |

## References

- Rumelhart, Hinton & Williams (1986), "Learning representations by back-propagating errors", Nature 323 — the paper that popularised backpropagation.
- Goodfellow, Bengio & Courville (2016), "Deep Learning", section 6.5 — back-propagation and computational graphs; section 6.2.2 — softmax with cross-entropy.
- Baydin, Pearlmutter, Radul & Siskind (2018), "Automatic Differentiation in Machine Learning: a Survey", JMLR 18 — reverse-mode automatic differentiation and its cost.
- Paszke et al. (2019), "PyTorch: An Imperative Style, High-Performance Deep Learning Library", NeurIPS — PyTorch and its autograd engine.
- PyTorch documentation, "Autograd mechanics" — how the graph is recorded and how .backward() and .grad work.

Full citations: [`references/bibliography.md`](../../references/bibliography.md)

## Code for this episode

- [`code/ep06_backprop_manual_vs_autograd.py`](code/ep06_backprop_manual_vs_autograd.py)

## Next episode

**Gradient Descent and Training Neural Networks** — One step downhill is not learning yet. Next: many steps — learning rates, batches, and the optimizers that train real language models.
