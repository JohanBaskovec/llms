# Lesson 05: reading handwritten digits

The network looks at a 28×28 picture of a handwritten digit and says which
digit it is. You can **draw your own** and watch it guess.

**Data:** run `scripts/get_mnist.sh` once. It downloads MNIST, the classic
collection of 70,000 handwritten digits (by Yann LeCun, Corinna Cortes and
Christopher Burges), into `data/`. The web version comes with a sample of
8,000 + 2,000 digits.

## A picture is 784 numbers

Each picture is 28 × 28 = 784 pixels, each a number from 0 (paper) to 1 (ink).
To the network, a digit is just a row of 784 numbers. It has no idea they
form a picture.

The network is lesson 04's, with bigger layers:

```
784 pixels  →  128 neurons (relu)  →  10 neurons  →  10 scores, one per digit
```

That's 784 × 128 + 128 + 128 × 10 + 10 = **101,770 knobs**. With lesson 03's
one-number-per-box engine, this would be unbearably slow. With tensors it
trains live.

## Ten answers: softmax

Lesson 03 had two classes and one score (positive or negative). Now there
are ten possible answers, so the network gives ten scores. Scores can be any
number, like `-4.5, -2.9, 2.9, 5.5, …, 13.9, …`. **Softmax** turns them into
probabilities:

```
probability of digit j  =  e^(score j)  /  (e^(score 0) + e^(score 1) + ... + e^(score 9))
```

- `e^score` is always positive, so every probability is positive.
- Dividing by the total makes them add up to exactly 1 (100%).
- The biggest score gets the biggest probability, and because `e^x` grows so
  fast, a score just a few points ahead of the others ends up with nearly all of it.

The bars next to the pad are these ten probabilities.

## The loss: cross-entropy

How should we grade probabilities? Look only at the probability the network
gave to the **right** answer, and take `-log` of it:

| network said for the right digit | loss = −log(p) |
|---|---|
| 99% (sure and right) | 0.01 |
| 50% (unsure) | 0.69 |
| 10% | 2.3 |
| 1% (sure and wrong) | 4.6 |

Right and confident costs almost nothing. Wrong and confident costs a lot.
This is **cross-entropy**, and it's exactly how LLMs are trained: an LLM
gives a probability to every possible next word, and the loss is `-log` of
the probability it gave to the word that actually came next.

The slope rule turns out to be lovely (see `tg_softmax_ce` in
[`common/tensor.h`](../../common/tensor.h)):

```
slope of the loss wrt score j  =  (probability given to j)  −  (1 if j is the right answer, else 0)
```

Gave 30% to a wrong digit? Its score gets pushed down, in proportion to 0.3.
Gave only 60% to the right one? Its score gets pushed up, in proportion to 0.4.

## Batches

There are 60,000 training digits. Computing the loss over all of them for
every single step would be slow. Instead each step picks **32 random digits**
(a **batch**), computes the loss and slopes on just those, and takes a step.

The direction is a bit noisy (32 digits are not all 60,000), but it's
roughly right and about 2,000 times cheaper. Many slightly-wrong steps beat
few perfect ones. This is **stochastic gradient descent**, and every large
model is trained this way. An **epoch** is one pass's worth of digits: 60,000
seen.

## The test set: did it learn to read, or just memorise?

The network trains on the **training** digits. A separate set of 10,000
**test** digits is never used for training: it's only used to check. Doing
well on training digits is easy to fake by memorising them. Doing well on
digits never seen before means the network learned something general about
what a 3 looks like.

This is the most important habit in machine learning: **always measure on
data the model didn't train on.**

## What you're looking at

- **The pad and "what the network sees":** MNIST digits were scaled to fit a
  20×20 box and centred by their centre of mass. Your drawing is processed
  the same way, or the network would see something unlike anything it
  trained on. (Try drawing a tiny digit in a corner: it still works.)
- **The 128 squares:** each hidden neuron's 784 weights, drawn as a 28×28
  picture. Orange: ink there makes the neuron fire more. Blue: less. They
  look noisy, but squint and you'll see blurry strokes, loops and edges:
  each neuron checks for ink in some places and no ink in others.
- **Accuracy chart:** train (blue) and test (yellow). Both rise fast, then
  creep up slowly.
- **Mistakes:** test digits it currently gets wrong. Many are genuinely
  hard: a 4 that looks like a 9, a 7 that looks like a 1. Some are just odd.

## Experiments

1. **Draw digits.** Try each of 0–9. Then try to fool it: a 1 with a big flag,
   a 7 with a bar across, a very slanted 4. Watch the probabilities shift as
   you add strokes.
2. **Press T** a few times to see real test digits and how sure it is,
   including the cross-entropy loss for that digit.
3. **Watch the gap between train and test accuracy.** In the web version
   (only 8,000 training digits) train accuracy ends up several points higher
   than test: the network starts memorising its training digits. This is
   **overfitting**. Natively, with all 60,000, the gap is much smaller: more
   data is the best cure.
4. **Learning rate:** UP a few times (0.8, 1.6...) and the loss jumps around
   or collapses. DOWN, and it learns slowly but steadily.
5. **Press R** and watch the filters at the very start: pure noise. Within a
   second, faint structure appears.

## Where this is going

This network maps 784 pixels to 10 probabilities. An LLM maps "the text so
far" to probabilities for every possible next piece of text, using softmax
and cross-entropy, trained in batches and checked on held-out text.
Lesson 06 makes the first, tiny language model: one that predicts the next
**letter**.
