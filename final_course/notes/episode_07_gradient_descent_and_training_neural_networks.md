# Episode 7: Gradient Descent and Training Neural Networks

*Module 2 · Neural networks from the ground up*

> From one step downhill to a network that has actually learned

## Learning objectives

- Describe gradient descent as a loop: forward pass, loss, backward pass, update — and reproduce TinyNet's 20-step training run.
- Read a loss landscape, and explain why each step goes opposite to the gradient.
- Predict what happens when the learning rate is too small, about right, or too large.
- Distinguish batch, stochastic and mini-batch gradient descent, and define batch size, iteration and epoch.
- Explain convergence, local minima and saddle points, and why training needs many small steps.
- Recognise underfitting and overfitting from training and validation loss, and explain weight decay, dropout and early stopping.
- Explain why weights are initialised randomly at a carefully chosen scale, and why gradients vanish or explode in deep networks.
- Write down the momentum, Adam and AdamW updates and say what every symbol does.

## Five key takeaways

1. Gradient descent repeats one loop: forward pass, loss, backward pass, update.
2. The learning rate sets the step size: too small and training crawls, too large and it diverges.
3. Mini-batches give cheap, slightly noisy gradients; one update is an iteration, one pass over the data an epoch.
4. Overfitting is validation loss rising while training loss falls; weight decay, dropout and early stopping fight it.
5. Good initialization keeps gradients from vanishing or exploding, and AdamW is the standard optimizer for LLMs.

## Review questions

1. **What are the four parts of one gradient descent step?**

   <details><summary>Answer</summary>

   A forward pass (compute the prediction), the loss (measure the error), a backward pass (backpropagation gives the gradient of the loss with respect to every parameter), and the update (each parameter moves by −η times its gradient).

   </details>

2. **What goes wrong when the learning rate is too small? And when it is too large?**

   <details><summary>Answer</summary>

   Too small: every step is tiny, so the loss falls very slowly and training wastes time. Too large: each step overshoots the minimum and lands higher up on the other side, so the loss oscillates and can grow without limit (training diverges).

   </details>

3. **A dataset has 50,000 examples and the batch size is 100. How many iterations make one epoch?**

   <details><summary>Answer</summary>

   50,000 ÷ 100 = 500 iterations. An iteration is one parameter update from one batch; an epoch is one full pass over the training data.

   </details>

4. **Training loss keeps falling, but validation loss starts to rise. What is happening, and what can you do?**

   <details><summary>Answer</summary>

   The model is overfitting: it is memorising the particular training examples (including their noise) instead of the underlying pattern. Remedies: regularization such as weight decay or dropout, early stopping at the lowest validation loss, more training data, or a smaller model.

   </details>

5. **What two running averages does Adam keep, and what is each one for?**

   <details><summary>Answer</summary>

   m, a running average of recent gradients, which acts as momentum and smooths the direction; and v, a running average of recent squared gradients, which measures how large that parameter's gradients usually are. The update divides m̂ by √v̂ (plus ε), so every parameter gets its own step size.

   </details>

## Exercises

1. By hand: the sigmoid's slope is at most 0.25. How much of a gradient survives 3 sigmoid layers? And 5? Then use the update w ← w − η·2w for L(w) = w² to show why any learning rate above 1 must diverge.
2. Run python_demos/ep07_training_loop.py. In part 1, train TinyNet with learning rates 0.01 and 1.0 and compare the loss after 20 steps. In part 6, give plain SGD the learning rate 0.041 and explain what you see.

## New terms in this episode

| Term | Meaning |
|---|---|
| **Gradient descent** | The training procedure: compute the gradient of the loss, move every parameter a small step in the opposite direction, and repeat. |
| **Loss landscape** | The loss viewed as a surface over the parameters: every setting of the parameters is a location, and the loss is the height there. |
| **Divergence** | Training that gets worse instead of better: the loss grows from step to step, typically because the learning rate is too large. |
| **Batch gradient descent** | Gradient descent in which every update uses the gradient computed from the entire training set. |
| **Stochastic gradient descent (SGD)** | Gradient descent in which each update uses one randomly chosen example; also used loosely for the mini-batch version. |
| **Mini-batch** | A small random group of training examples used together for one update; its averaged gradient is a cheap, slightly noisy estimate of the true gradient. |
| **Batch size** | The number of examples in one mini-batch. |
| **Iteration (step)** | One update of the parameters: one forward pass, one backward pass and one update on one batch. |
| **Epoch** | One complete pass through the training data. Iterations per epoch = number of examples ÷ batch size. |
| **Convergence** | The state in which further training no longer reduces the loss noticeably. |
| **Global minimum** | The point of the loss landscape with the lowest loss anywhere. |
| **Local minimum** | A point where every small move increases the loss, although a lower point exists elsewhere. |
| **Saddle point** | A point where the gradient is zero but the surface goes down in some directions and up in others; gradient descent slows down near it. |
| **Underfitting** | A model too simple to capture the pattern in the data: high loss on training and validation data alike. |
| **Overfitting** | A model that has memorised its training examples, noise included: low training loss, but high loss on new data. |
| **Validation set** | Data held back from training and used only to measure how well the model works on examples it has not seen. |
| **Regularization** | Any technique that reduces overfitting, usually by limiting how freely the model can fit the training data. |
| **Weight decay (L2 regularization)** | Adding a penalty λ·Σw² to the loss — or, equivalently for plain gradient descent, shrinking every weight slightly at each step — so that large weights are discouraged. |
| **Dropout** | Randomly switching off a fraction of the neurons at every training step, so that the network cannot rely on any single neuron; all neurons are active at inference. |
| **Early stopping** | Ending training when the validation loss stops improving. |
| **Weight initialization** | The choice of starting values for the parameters before training begins. |
| **Symmetry problem** | If neurons in a layer start with identical weights they receive identical gradients and stay identical for ever; random initialization breaks the symmetry. |
| **Xavier (Glorot) initialization** | Random initial weights with variance scaled to the number of inputs and outputs of the layer, designed for sigmoid and tanh layers. |
| **He (Kaiming) initialization** | Random initial weights with standard deviation √(2 / number of inputs), designed for ReLU-type layers. |
| **Vanishing gradients** | Gradients that shrink towards zero as they are propagated back through many layers, because many factors smaller than 1 are multiplied together; early layers then barely learn. |
| **Exploding gradients** | Gradients that grow uncontrollably as they are propagated back through many layers, because many factors larger than 1 are multiplied together. |
| **Gradient clipping** | Scaling a gradient down whenever its overall size exceeds a chosen limit, to keep updates stable. |
| **Optimizer** | The rule that turns gradients into parameter updates, for example plain gradient descent, momentum, Adam or AdamW. |
| **Momentum** | An optimizer that moves along a running, fading sum of past gradients (m ← βm + g) instead of the current gradient alone, like a heavy ball that keeps its speed. |
| **Adam** | Adaptive moment estimation: an optimizer that keeps running averages of the gradient (m) and of the squared gradient (v) and steps by η·m̂/(√v̂ + ε), giving each parameter its own step size. |
| **Bias correction** | In Adam, dividing m and v by (1 − βᵗ) to compensate for the fact that both averages start at zero. |
| **AdamW** | Adam with decoupled weight decay: the weights are shrunk directly (w ← w − ηλw) instead of adding the penalty to the gradient. The standard optimizer for training LLMs. |

## References

- Goodfellow, Bengio & Courville (2016), "Deep Learning", chapters 7 (regularization) and 8 (optimization) — gradient descent, mini-batches, initialization, momentum, Adam.
- Robbins & Monro (1951), "A Stochastic Approximation Method", Annals of Mathematical Statistics 22(3) — the origin of stochastic gradient methods.
- Polyak (1964), "Some methods of speeding up the convergence of iteration methods", USSR Computational Mathematics and Mathematical Physics 4(5) — the heavy-ball (momentum) method.
- Dauphin et al. (2014), "Identifying and attacking the saddle point problem in high-dimensional non-convex optimization", NeurIPS 2014, arXiv:1406.2572 — saddle points, rather than poor local minima, dominate in high dimensions.
- Glorot & Bengio (2010), "Understanding the difficulty of training deep feedforward neural networks", AISTATS 2010 — Xavier/Glorot initialization.
- He, Zhang, Ren & Sun (2015), "Delving Deep into Rectifiers", ICCV 2015, arXiv:1502.01852 — He/Kaiming initialization.
- Bengio, Simard & Frasconi (1994), "Learning long-term dependencies with gradient descent is difficult", IEEE Transactions on Neural Networks 5(2) — vanishing gradients.
- Pascanu, Mikolov & Bengio (2013), "On the difficulty of training recurrent neural networks", ICML 2013, arXiv:1211.5063 — exploding gradients and gradient clipping.
- Srivastava et al. (2014), "Dropout: A Simple Way to Prevent Neural Networks from Overfitting", JMLR 15.
- Kingma & Ba (2015), "Adam: A Method for Stochastic Optimization", ICLR 2015, arXiv:1412.6980.
- Loshchilov & Hutter (2019), "Decoupled Weight Decay Regularization", ICLR 2019, arXiv:1711.05101 — AdamW.
- PyTorch documentation, torch.optim (SGD, Adam, AdamW) — https://pytorch.org/docs/stable/optim.html

Full citations: [`references/bibliography.md`](../../references/bibliography.md)

## Code for this episode

- [`code/ep07_training_loop.py`](code/ep07_training_loop.py)

## Next episode

**Tokenization and Embeddings** — We now know how a neural network computes and how it learns. Next, the course turns to language: how text becomes the numbers a network can work with.
