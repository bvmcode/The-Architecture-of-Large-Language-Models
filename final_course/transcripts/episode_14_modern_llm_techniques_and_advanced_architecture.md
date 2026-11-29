# Episode 14: Modern LLM Techniques and Advanced Architecture

*Module 4 · How LLMs are trained and used*

> A map of what today's systems add — to the architecture, to training, and to deployment

**Transcript** · Runtime: 19:07

## [0:00] Opening

We now know how a language model is built, how it is trained, and how it generates text. But the
systems people use today add many refinements to that core. This episode is a guided tour of the
most important ones — and, just as importantly, of where each one belongs.

## [0:19] Where we left off

In the last episode, we ran a trained model. It read the prompt, produced a probability for every
possible next token, sampled one, appended it, and went round again. We shaped that choice with
temperature, top-k and top-p. And we met the KV cache: the stored keys and values of every earlier
token, so that nothing is computed twice. Hold on to that cache. One of today's techniques exists to
shrink it.

## [0:48] A map in three parts

There are many techniques ahead, so we need a map. A model's life has three stages, and every
technique today belongs to one of them. First, architecture: how the base model itself is built. The
layers, and what is inside them. Second, training and fine-tuning: how the parameters get their
values, and how they are adjusted afterwards. Third, deployment: what happens once the parameters
are final, and the model must serve real users quickly and cheaply. One warning. No model uses all
of these. Each real system picks a selection — and for many commercial models, the details are
simply not published.

## [1:30] Scale: parameters, data, compute

First, the force behind everything: scale. In Episode 1, we said a large language model is large in
three ways: parameters, data, and compute. How much does more of each actually buy? In 2020, Kaplan
and colleagues measured it. The result was remarkably regular. As the number of parameters grows,
the loss falls smoothly, along a predictable curve called a power law. A power law has the form L ∝
N^(−α): the loss L is proportional to the parameter count N, raised to a small negative power, α. In
their experiments, α was about 0.076. So ten times the parameters gives a loss about 16% lower.
Similar laws hold for data and for compute. The returns are steady, but they diminish. So how should
a fixed compute budget be spent? Compute is roughly parameters times training tokens. A bigger model
means fewer tokens, and the other way round. In 2022, Hoffmann and colleagues found the lowest loss
in the middle: model size and data should grow together. Their model, Chinchilla, used about twenty
training tokens per parameter.

## [2:47] Architecture · Mixture of Experts

Now the first box: architecture. Recall the transformer block from Episode 10: attention, then a
feed-forward network. In GPT-2 small, that network holds two thirds of the block's parameters. To
add capacity, we could make it bigger. But every token passes through every weight, so the cost per
token grows just as fast. Think of a hospital. It employs many specialists, but each patient sees
only one or two, sent by a triage desk. A Mixture of Experts layer works the same way. The single
feed-forward network is replaced by several, called experts: here, eight. In front of them sits a
small router network — the triage desk. A token's vector arrives. The router gives every expert a
score, softmax turns the scores into probabilities, and only the top few experts — here, two —
actually run. Their outputs are blended, weighted by the router's probabilities. For this token, the
other six experts do no work at all.

## [3:53] Architecture · The routing equation

In symbols: g = softmax(W_r x). W_r is the router's weight matrix, x is the token's vector, and g
holds one probability per expert. Keep the top k entries, rescale them so they sum to one, and the
output y is the sum, over the chosen experts only, of gᵢ times what expert i computes. In our demo,
the router gives the token "cat" 0.48 for expert four and 0.39 for expert seven. Rescaled, those
become 0.56 and 0.44. This is called sparse activation. Two experts out of eight: each token uses a
quarter of the expert parameters. Eight times the capacity, for about twice the work. The trade-
offs: all eight experts must still sit in memory. And the router must learn to spread tokens evenly
— in our untrained demo, three experts receive nothing. Some published models are built this way —
the Switch Transformer routes each token to a single expert — and many others are not.

## [5:04] Architecture · Sharing keys and values

Next in the architecture box: attention itself. In multi-head attention, from Episode 10, every head
has its own queries, its own keys and its own values. The cost shows up at inference. The KV cache
stores keys and values for every head, in every layer, for every token. With GPT-2 small's sizes —
12 layers, 12 heads, 64 numbers each, 1,024 tokens — that is almost 19 million numbers for a single
conversation. The idea: let heads share. In grouped-query attention, each head keeps its own
queries, but a group of heads shares one set of keys and values. With four groups of three, the
tensor of keys shrinks from twelve heads to four — and the cache to a third of its size. Take it to
the limit — one set of keys and values for all the heads — and we have multi-query attention. The
cache is twelve times smaller. The trade-off is quality: sharing everything can cost accuracy, and
grouping is the compromise. GPT-2 itself uses neither; we only borrowed its sizes.

## [6:18] Architecture · FlashAttention

The third item changes no parameters at all. It changes how attention is computed on the hardware.
Attention scores form a matrix, T by T: every token against every token. At 8,192 tokens, that is 67
million scores for every head. A GPU has a little very fast memory, and a lot of slower memory. A
matrix this big lives in the slow part, and moving it back and forth becomes the bottleneck.
FlashAttention, from Dao and colleagues in 2022, cuts the work into blocks small enough for the fast
memory, and keeps only a running total for each row of the softmax. The full matrix is never stored.
And this is exact, not an approximation: in our demo, the block-by-block answer matches the standard
one down to rounding error. Same result, less memory, more speed. Strictly, it is an implementation
of attention, not a new architecture.

## [7:19] Training · Fine-tuning

On to the second box: training and fine-tuning. Pretraining, from Episode 12, gives us a base model:
a superb predictor of the next token, and nothing more. Ask it a question, and it may simply
continue with another question — because that is a plausible continuation of the text. Fine-tuning
means continuing to train a pretrained model on a narrower dataset. The same forward pass, the same
loss, the same backpropagation — only the data is new. In supervised fine-tuning, that data is
instruction and response examples, written or checked by people. The model still only predicts the
next token. But now the likeliest continuation of an instruction is a helpful answer. That is how a
base model becomes an assistant. The cost: every parameter is updated, so each fine-tuned version is
a full-sized copy of the model.

## [8:16] Training · Learning from preferences

An example shows the model one good answer. But people often find it easier to say which of two
answers is better. So we collect preference pairs: a prompt, a preferred response, and a rejected
one. Training on such pairs is called preference optimization. One method is Direct Preference
Optimization, from Rafailov and colleagues in 2023. It compares the model being trained with a
frozen copy of where it started: the reference model. Its loss is small when the model has raised
the probability of the preferred response, relative to the reference, by more than that of the
rejected one. Here π(y) is the probability the model gives a whole response y, π_ref is the
reference, σ is the sigmoid from Episode 3, and β sets how firmly the model is tied to the
reference. At the start, the two models agree, and the loss is 0.693. Push the preferred response up
and the rejected one down, and it falls. Plain gradient descent, on a new loss.

## [9:25] Training · RLHF

The older, more elaborate route is reinforcement learning from human feedback: RLHF. Ouyang and
colleagues used it in 2022 to train InstructGPT. Let's draw the loop. Step one. The model writes
several responses to a prompt, and human labellers compare them: this one is better than that one.
Step two. A second network, the reward model, is trained to predict those preferences. It reads a
prompt and a response, and outputs one number: a score. Step three. The language model generates,
the reward model scores, and the language model's parameters are updated to make high-scoring
responses more likely. That is reinforcement learning: learning from a reward, rather than from a
correct answer. The classic algorithm is PPO, proximal policy optimization. And there is a leash.
The objective is the reward r, minus β times a penalty that grows as the model's probabilities drift
from the original model's. Without it, the model learns to exploit the reward model's blind spots.
The price of RLHF is complexity: two models, human labelling, and delicate training.

## [10:43] Training · LoRA

Now, back to that cost. With full fine-tuning, every customised version is a complete copy of the
model — billions of numbers each. Parameter-efficient fine-tuning asks: can we adapt a model by
training only a few new parameters? The best-known answer is LoRA: low-rank adaptation. Take one
weight matrix, W, from the pretrained model. Freeze it. Beside it, add two thin matrices: A and B.
Their product, B·A, has the same shape as W. That product is the update, ΔW. So the layer now
behaves as W′ = W + B·A. The inner dimension, r, is called the rank, and it is chosen to be tiny.
Take a 768 × 768 matrix, and a rank of 8. W holds 589,824 numbers, all frozen. A and B together hold
2 × 8 × 768 = 12,288: about 2% as many. During training, gradients flow as usual, but only A and B
are updated. In our toy demo, the loss falls from 1.2 to almost zero, while W does not move at all.
Why can such a thin update work? The hypothesis behind LoRA is that fine-tuning only needs to change
the weights in a few directions. Often, that is enough. The benefits are practical. An adapter is a
small file. One frozen base model can serve many of them. And once merged into W, an adapter adds no
cost at inference.

## [12:24] Deployment · Quantization

The third box: deployment. The parameters are final. The question now is how to run them cheaply.
Start with their size. Each weight is normally stored as a 32-bit floating-point number.
Quantization stores it with fewer bits: eight, or even four. Here is how. Take a small weight
matrix. Find its largest absolute value, 1.27, and divide by the largest 8-bit integer, 127. That
gives the scale: 0.01. Divide every weight by the scale, and round. Now each weight is a small whole
number. Those integers are what we store — plus the one scale. To use the weights, multiply back. We
do not recover them exactly: 0.418 has become 0.42. The largest rounding error here is 0.004. With
four bits, there are only fifteen levels. The same matrix now has errors up to 0.083 — about twenty
times larger. That is the trade. Memory drops four-fold or eight-fold. Eight bits typically costs
very little accuracy; four bits needs more careful methods than plain rounding.

## [13:40] Deployment · Distillation

Quantization shrinks each number. Distillation shrinks the network itself: a large, accurate teacher
model trains a much smaller student. The key idea, from Hinton and colleagues in 2015: the student
learns not just the correct token, but the teacher's entire probability distribution. Take our next-
token example. The teacher says "mat" is most likely — but also that "floor" is plausible, and
"moon" is absurd. That ranking of the wrong answers is knowledge. A temperature above one — the same
temperature as in the last episode — softens the distribution, so the small probabilities become
visible. These are called soft targets. The loss is the cross-entropy from Episode 5, generalised: L
= −Σ pᵢ ln sᵢ, with pᵢ the teacher's probability for candidate i, and sᵢ the student's. Minimising
it pulls the student's distribution onto the teacher's. The trade-off: the student is smaller and
faster, but it rarely matches its teacher completely.

## [14:51] Deployment · Retrieval-augmented generation

The last technique changes neither the weights nor their format. A frozen model knows only its
training data. Ask about your own documents, and it cannot know. Retrieval-augmented generation, or
RAG, works like an open-book exam. Before the model answers, we look up relevant text and place it
in the prompt. Here is the lookup. In advance, every document is turned into a vector by an
embedding model. The question becomes a vector too. Then we compare them with cosine similarity: the
dot product of two vectors, each scaled to length one. It is the similarity score from Episode 2. In
our hand-made example, the two library sentences score 0.99 and 0.97. The others score far lower. So
the top two are retrieved. They are pasted into the prompt, ahead of the question — and the ordinary
model reads it all, and answers. Notice what changed: the input, not the model. The limits: the
answer is only as good as what was retrieved, and retrieved text takes up context window.

## [16:01] The map, completed

Let's complete the map. In the architecture of the base model: mixture of experts, grouped-query and
multi-query attention — and FlashAttention, as a faster way to compute attention. In training and
fine-tuning: supervised fine-tuning, preference optimization, RLHF, and LoRA. And scaling laws guide
how big to build, and how long to train. In deployment: quantization, distillation, and retrieval-
augmented generation. The boxes matter. Architecture is fixed before training begins. Fine-tuning
changes the parameters. Deployment techniques make a finished model cheaper, or better informed. And
remember: any given model uses a selection. One might combine grouped-query attention, LoRA adapters
and four-bit weights. Another, a completely different set.

## [16:57] Recap

Let's recap, with five key takeaways. One. Loss falls roughly as a power law as parameters, data and
compute grow; model size and data should grow together. Two. Mixture of experts runs only a few
experts per token; shared keys and values shrink the KV cache. Three. Fine-tuning continues training
on narrower data: instructions, human preferences, or RLHF. Four. LoRA freezes W and trains a low-
rank update B·A: about 2% as many numbers at rank 8. Five. Quantization, distillation and RAG make a
finished model cheaper or better informed. No model uses every technique.

## [17:42] Review questions

Here are five questions to check your understanding. Pause the video and try each one. For a fixed
compute budget, why is the largest possible model not the best choice? In a mixture-of-experts layer
with 8 experts and top-2 routing, what fraction of the expert parameters does one token use — and
what must still be stored? What do the heads share in grouped-query attention, and why does that
shrink the KV cache? A 768 × 768 matrix gets a LoRA adapter of rank 4. How many trainable numbers is
that? Does retrieval-augmented generation change the model's parameters? What does it change?

## [18:26] Exercises

And two exercises. First: in this episode's demo, change the LoRA rank from 8 to 2, and then to 32.
Count the trainable numbers, and watch the final loss. The hidden change in the toy task has rank 4.
Second: by hand, quantize the small matrix from this episode to 2 bits. What is the scale, which
integers are stored, and what is the largest error?

## [18:53] Next episode

In the next episode, we stop describing and start building: a complete, tiny GPT in PyTorch, written
line by line, trained on real text, and made to generate. I'll see you there.

