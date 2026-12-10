# Lesson 03: a neural network

Lessons 00 to 02 gave us every ingredient: a loss, gradient descent, and
autograd to find the slopes. Now we put them to work on a model far too
big to differentiate by hand: a real neural network with 337 knobs.

## The task: which colour is this spot?

Points on a plane are either **orange** or **blue**. Given a position
`(x, y)`, the network must say which. It answers with one number, the
**score**: positive means orange, negative means blue. The background of the
left panel shows the network's answer at *every* spot, and the white line is
the **boundary**, where the answer flips.

The loss is the same squared error as before: orange points should get a
score of +1, blue ones −1. The further off, the bigger the loss.

## A neuron

Lesson 01's neuron took one input: `w × x + b`. A neuron in a network takes
several, gives each its own weight, and adds them up. Then it does one more
thing:

```
out = tanh( w1 × in1 + w2 × in2 + ... + b )
```

`tanh` is an **activation function**. It squashes any number into −1 … +1:
big positive numbers become ≈ +1, big negative ones ≈ −1, and numbers near 0
pass through almost unchanged. It's a bend: a simple way to make something
that isn't a straight line.

## Layers and networks

A **layer** is a row of neurons that all read the same inputs. A **network**
stacks layers: each layer's outputs are the next layer's inputs.

```
(x, y)  →  layer 1: 16 neurons  →  layer 2: 16 neurons  →  1 neuron  →  score
```

Every arrow between two neurons is one weight, and every neuron has a bias.
That's 2×16+16 + 16×16+16 + 16+1 = **337 knobs**. Gradient descent tunes
all of them at once, using the slopes from autograd.

## What the pictures on the right show

Each little square is one neuron. It shows that neuron's output for every
spot of the plane (orange = positive, blue = negative), so you can see what
each neuron has learned to respond to.

- **Inputs:** just `x` (left to right) and `y` (bottom to top).
- **Layer 1:** each neuron is a weighted sum of `x` and `y`, so it can only
  split the plane with a *straight* edge, softened by `tanh`. Look: every
  layer-1 square is a straight cut at some angle.
- **Layer 2:** each neuron combines 16 of those cuts. Now curves and
  corners appear.
- **Output:** combines layer 2 into the final answer: the spiral.

This is the core idea of deep learning: **each layer builds more complex
shapes out of the simpler shapes of the layer before.** In an LLM, early
layers pick up on letters and common word pieces, and later layers on grammar
and meaning. Same principle.

## Why the activation function matters

Press **A** until it says "none". Without `tanh`, a neuron is just a weighted
sum, and a weighted sum of weighted sums is... still a weighted sum. However
many layers you stack, the whole network collapses into one straight line.
The bend is what lets layers add something.

## Experiments

1. **Watch the spiral** (dataset 4). Early on the boundary is a blob; it
   slowly winds itself around the arms. Accuracy climbs to 100%.
2. **Press 1** (two blobs), then **H** until "no hidden layer (1 neuron)".
   One straight line separates them: a single neuron is enough.
3. **Press 2** (circle). A single neuron can't do it: no straight line puts
   a disc on one side and a ring on the other. It gets stuck around 50%,
   which is no better than a coin flip.
4. **Press H** once (1 hidden layer of 4). Four neurons = four straight cuts,
   combined into a closed shape around the orange points (often a
   triangle or a square, look at the four layer-1 squares).
5. **Press A twice** (activation none). Back to one straight line and ~50%,
   even with the hidden layer. That's the "why activation matters" point.
6. **Press A** again (relu: `max(0, v)`, the most popular bend today). It
   bends at a hard corner instead of smoothly, so the boundary is made of
   straight pieces joined at corners: clearest with 4 neurons, nearly round
   with 16. Some relu neurons may go blank: they ended up outputting 0
   everywhere, so their slope is 0 and gradient descent can't revive them.
   These are called **dead neurons**.
7. **Press 3** (xor) with "no hidden layer": impossible for one line. This
   exact problem was famously used in the 1960s to argue neural networks
   were a dead end. Hidden layers solve it.
8. **Learning rate:** with UP a few times, the loss curve gets spiky or blows
   up. With DOWN, everything is slower. Same lesson as lessons 00 and 01.

## The code

- [`common/autograd.h`](../../common/autograd.h) gained `tanh` and `relu`:
  for each, a forward rule (`tanh(a)`) and a slope rule (`1 − tanh(a)²`).
  Adding an operation to autograd is always just these two lines.
- In `main.c`, `net_graph()` builds the network's calculation out of
  autograd nodes for one point, and `train_step()` does it for all 200 points,
  adds up the loss, calls `ag_backward()`, and nudges every weight. That's
  the training loop of every neural network.
- `net_eval()` is the same calculation with plain numbers, used to draw the
  pictures (no slopes needed for drawing).

## A note on speed

Every training step builds a graph of about 140,000 nodes (200 points × ~700
nodes each), then walks it backwards. Doing it one number at a time like this
is clear but slow. Real libraries group numbers into big blocks (**tensors**)
and do a whole layer in one operation. That's lesson 04, and it's what lets
us scale up to recognising handwritten digits.
