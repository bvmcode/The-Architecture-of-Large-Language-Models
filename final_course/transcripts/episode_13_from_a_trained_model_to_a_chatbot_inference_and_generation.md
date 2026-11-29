# Episode 13: From a Trained Model to a Chatbot: Inference and Generation

*Module 4 · How LLMs are trained and used*

> How frozen parameters turn a prompt into text, one token at a time — and the cache that makes it fast

**Transcript** · Runtime: 17:47

## [0:00] Opening

A trained language model is a file of frozen numbers. Yet you type a question, and an answer
appears, one word at a time. In this episode, we follow exactly how that happens: how text is
generated, how each next token is chosen, and the trick that makes it fast, the KV cache.

## [0:20] Where we left off

In the last episode, we trained a language model. The targets were the inputs shifted by one token,
so every position learned to predict the token that follows it. Each iteration ran a forward pass,
measured the cross-entropy loss, sent gradients backward, and let AdamW update the weights. Many
steps later, the loss is low, and the parameters are saved as a checkpoint. Now training stops, and
we start using the model.

## [0:51] Training versus inference

Using a trained model is called inference. It is the forward pass we assembled in episode eleven:
tokens in, logits out. But three things are different from training. First, the parameters are
frozen. Nothing is updated, however many prompts the model answers. Second, there is no loss, and no
backward pass. At inference there is no correct answer to compare against, so there is nothing to
compute a gradient from. Third, the input. In training, teacher forcing fed the model the true text
at every position. At inference, no true text exists beyond the prompt. So the model must continue
from its own output: each token it produces is appended to the input, and the model runs again.

## [1:38] Prefill, then decode

Let's follow a prompt. First it is tokenized: "The cat sat" becomes three token IDs. Then the whole
prompt goes through the model in a single forward pass. All positions are processed in parallel,
exactly as in training. This phase is called prefill, or prompt processing. The model produces
logits at every position. But we need only the last one: the prediction for the token that comes
next. Softmax turns those logits into the first next-token distribution. Then the second phase
begins: decoding. From here on, every forward pass adds exactly one token. So a prompt is read in
one parallel pass, while the answer is written one token per pass.

## [2:24] The generation loop

Let's watch the loop run, starting from "The cat sat". The distributions are illustrative: they come
from a toy model in this episode's demo code. Step one. The most likely next token is " on". We
append it. Step two. The context has changed, so the distribution has changed too. Now " the" leads,
with 73 percent. Step three is our familiar example: " mat", at 64 percent. Step four: a period,
which completes the sentence. Each token took a full forward pass, and then became part of the input
for the next. A model that feeds on its own output like this is called autoregressive.

## [3:07] Greedy decoding and sampling

But how exactly do we choose a token from a distribution? The simplest rule is greedy decoding:
always take the most probable token. In symbols: next = argmax over i of pᵢ. Here pᵢ is the
probability of token i, and argmax returns the position of the largest one. The largest is 0.638, so
greedy picks " mat". Run it again, and it picks " mat" again. Greedy decoding is deterministic. It
also has a known weakness. Always taking the single most likely token tends to give flat, repetitive
text, and can even trap the model in a loop. The alternative is to sample: draw a token at random,
each with a chance equal to its probability. Picture the probabilities as slices of a line from zero
to one, and pick a random point. 0.586 lands in " mat". 0.782 lands in " floor". 0.884, in " sofa".
Over 1,000 draws, " mat" came up 642 times: close to its probability of 0.638.

## [4:21] Temperature

Sampling gives variety. Temperature controls how much. It is a single positive number, T, that
reshapes the distribution before we sample. The rule: divide every logit by T, then apply softmax as
usual. pᵢ = e^(zᵢ/T) / Σⱼ e^(zⱼ/T). Here zᵢ is the logit of token i, T is the temperature, and the
sum runs over every token in the vocabulary. With T = 1, nothing changes: " mat" keeps its 0.638.
Now set T to 2. Every logit is halved: 3.2 becomes 1.6, and 2.1 becomes 1.05. The gaps between the
logits shrink, so the distribution flattens. " Mat" falls to 0.427, and " moon" rises from 1 percent
to 5. Set T to 0.5 instead, and every logit doubles. The gaps grow, and the distribution sharpens: "
mat" climbs to 0.876. As T approaches zero, all the probability piles onto the top token: sampling
turns into greedy decoding. As T grows large, every token becomes almost equally likely. Low
temperature: focused and predictable. High temperature: varied, and more likely to wander off.

## [5:50] Top-k sampling

Sampling has a risk. A real vocabulary has tens of thousands of tokens, and most would be nonsense
here. Each is unlikely, but together this long tail holds real probability. Top-k sampling cuts the
tail off: keep only the k most probable tokens, and discard the rest. With k = 2, we keep " mat" and
" floor". Their probabilities, 0.638 and 0.212, add up to only 0.850. So we renormalise: divide each
by 0.850. That gives 0.750 and 0.250, and we sample from those two.

## [6:33] Top-p (nucleus) sampling

But a fixed k is a blunt tool. Sometimes only one token makes sense, and sometimes fifty do. Top-p
sampling, also called nucleus sampling, adapts. Go through the tokens from most to least probable,
and keep the smallest set whose probabilities add up to at least p. Take p = 0.9. " Mat" alone gives
0.638. Adding " floor": 0.850, still short. Adding " sofa": 0.955. We have passed 0.9, so we stop.
These three tokens are the nucleus. Renormalised, they become 0.667, 0.222 and 0.110. Now watch it
adapt. When the model is confident, two tokens already reach 0.9. When it is unsure, the nucleus
widens to four. Top-k would keep two every time.

## [7:31] Repetition penalty

Even with sampling, a model can keep returning to words it has just used. A repetition penalty
pushes against that. The idea: for every token that already appears in the text, lower its logit. A
common rule divides a positive logit by a penalty slightly above one, and multiplies a negative
logit by it. Why two cases? Dividing −1 by 1.2 gives −0.83: higher, the wrong direction. Multiplying
gives −1.2, which is lower. Suppose " mat" has already been used, and the penalty is 1.2. Its logit
drops from 3.2 to 2.667, and its probability from 0.638 to 0.508. The other tokens share what it
lost.

## [8:24] Knowing when to stop

One question remains: when does the loop end? The vocabulary contains a special token that means
"the text is finished". It is called a stop token, or end-of-sequence token. In the training data,
it marked where each text ended, so the model learned to predict it. After our period, it is the
most probable next token. When it is selected, generation stops. In GPT-2, it is token number
50,256. As a safety net, there is also a maximum length: a limit on the number of new tokens. A
model that never produces its stop token is simply cut off.

## [9:06] One decoding step, in code

Put together, one decoding step is a short chain. Run the model. Penalise repeats. Apply
temperature. Softmax. Truncate with top-k or top-p. And choose. Then check for the stop token,
append, and go round again. Notice that none of these settings changes the model. They only change
how we read its output.

## [9:29] From loop to chatbot

So how does this loop become a chatbot? A chat looks like separate messages: a system instruction,
your question, and the assistant's reply. But the model only ever sees one sequence of tokens. So
the application flattens the conversation into a single text, with special marker tokens that say
where each turn starts and ends, and who is speaking. This recipe is called a chat template. The
markers here are one common style; each model family has its own. The sequence ends with an open
assistant turn. And the model does the only thing it can do: it predicts the next token, again and
again. When it produces the end-of-turn marker, that acts as the stop token. A chatbot is next-token
prediction, wrapped in a template.

## [10:20] The context window

With every turn, that sequence grows. And there is a hard limit on its length: the context window.
The context window is the maximum number of tokens the model can attend to at once. It has to hold
everything: the prompt, the conversation so far, and the answer being generated. GPT-2 small has a
context window of 1,024 tokens. Recent models accept far more: often a hundred thousand tokens or
more. What happens when the limit is reached? Something has to give. Typically the application drops
or summarises the oldest tokens, or simply rejects the request. And whatever falls outside the
window, the model cannot see at all. It has no other memory of the conversation.

## [11:09] Why generation is expensive

Now, the cost. Why does generating text take so much computation? First, every new token needs a
pass through the entire network: every layer, every attention head, every feed-forward network. In
GPT-2 small, that is twelve layers, for each single token. Second, the passes cannot run side by
side. Token five hundred cannot be computed before token four hundred and ninety-nine exists. Third,
attention. In every layer, the new token is compared with every token before it. So the longer the
text, the more work each step takes. And done naively, it is far worse than it needs to be.

## [11:52] Without a cache: recompute everything

Here is the naive loop. To get the next token, we run the whole sequence through the model. Then we
append one token, and run the whole sequence through again. Look inside one attention layer. Recall
from episode nine: every token has a query, a key and a value, and each score is one query times one
key. With four tokens, that is a 4 × 4 grid of scores. With five tokens, 5 × 5: twenty-five scores,
to gain one token. But look at what actually changed. The first four rows are exactly what we
computed one step ago. That is no accident. It follows from the causal mask of episode ten. A token
attends only to itself and to earlier tokens. So nothing appended later can change its vector, in
any layer. And if its vector never changes, neither do its key and its value. We keep recomputing
numbers we already have.

## [12:51] The KV cache

So we remember them. In every layer, we store the keys and the values of all tokens processed so
far. This store is the KV cache: K for keys, V for values. Now a decoding step handles only the
newest token. In each layer, we compute its query, its key and its value: three small vectors. Its
key and its value are appended to the cache. Then its query is scored against every key in the
cache. Softmax turns the scores into weights, and the weights blend the cached values. That is one
new row of the attention matrix, and nothing else. The next token adds one more row. The grey rows
above were computed earlier, and are never touched again. Notice there is no cache for queries. A
token's query is needed only for its own row, and old rows are never recomputed. And the cache is
first filled by prefill: one parallel pass over the prompt stores its keys and values in every
layer.

## [13:54] What the cache saves, and what it costs

How much does this save? Let's count attention scores, for one head in one layer, when the context
holds t tokens. Without the cache, a step computes t × t scores: the work grows with the square of
the length. With the cache, just t: one query against t keys. Now add up every step, as a sequence
grows to n tokens. Without the cache, the total grows roughly like n³/3. With it, like n²/2. For
1,000 tokens, that is about 334 million scores, against half a million: more than six hundred times
fewer. The rest of each layer benefits too: only the newest token passes through the feed-forward
network, instead of all of them. In our demo, both versions generate exactly the same tokens. The
cache changes the cost, never the result. The price is memory. The cache holds a key and a value for
every token, in every layer, across all heads. For GPT-2 small with a full context, that is about 19
million numbers. For large models with long contexts, it runs to gigabytes.

## [15:09] Two numbers to know

All this explains two numbers you will meet whenever the speed of a model is discussed. Time to
first token: how long you wait before the answer begins. It is mostly prefill, so it grows with the
length of the prompt. And tokens per second: how fast the answer then streams out. That is the
decode loop: one forward pass per token.

## [15:32] Recap

Let's recap, with five key takeaways. One. Inference is the forward pass with frozen parameters: no
loss, no gradients, and the model continues from its own output. Two. The prompt is read in one
parallel prefill pass. After that, each forward pass adds one token. Three. Temperature divides the
logits by T before softmax. Top-k and top-p cut off the unlikely tail. Four. Generation ends at a
stop token or a length limit, and everything must fit in the context window. Five. The KV cache
stores every layer's keys and values, so each step computes only the newest token's row.

## [16:15] Review questions

Here are five questions to check your understanding. Pause the video and try to answer each one out
loud. Name three ways in which inference differs from training. Why can the prompt be processed in a
single pass, while the answer needs one pass per token? Two tokens have logits 2 and 0. What happens
to their probabilities when the temperature goes from 1 to 2? How do top-k and top-p differ when the
model is very confident about the next token? And: why do the keys and values of earlier tokens
never change during generation, and what does the KV cache do with that fact?

## [16:56] Exercises

And two exercises. First, by hand: four tokens have probabilities 0.5, 0.3, 0.15 and 0.05. Apply
top-k with k = 3, then top-p with p = 0.75. Which tokens survive, and with what probabilities?
Second: run this episode's demo, and make the KV-cache experiment generate 250 tokens instead of 59.
First predict how the two counts of attention scores will change.

## [17:33] Next episode

In the next episode, we look at the techniques behind today's largest models: mixture of experts,
leaner attention, fine-tuning with LoRA, quantisation, and retrieval. I'll see you there.

