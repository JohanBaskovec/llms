# Lesson 00: slopes, and walking downhill

Every neural network, LLMs included, is trained with a single idea:
**if you know which way is downhill, you can find the bottom by taking small steps.**
This lesson is that idea with one knob, so you can see every number.

## 1. A function is a landscape

A function takes a number and gives one back: `f(x) = x²` turns 3 into 9.
Plot `f(x)` for every `x` and you get a curve: the blue line on top.
Think of it as a landscape. `x` is where you stand, `f(x)` is how high you are.

In machine learning `f` will be the **loss**, "how wrong the model is", and
`x` will be a knob of the model. Low ground = a good model. We want the lowest point.

## 2. The slope says which way is downhill

The **slope** at a point is how steep the curve is there:

| slope | meaning | to go down... |
|-------|---------|---------------|
| positive | going right goes **up** | step **left** |
| negative | going right goes **down** | step **right** |
| zero | flat: valley floor (or hilltop) | you've arrived |

The **yellow line** touching the ball is the *tangent*: the straight line
with exactly the curve's slope at that point.

The bottom plot shows the slope at every `x` at once. Wherever it crosses
zero, the top curve is flat: that's where the valleys (and hilltops) are.

## 3. Measuring a slope: rise over run

How do you get a number for "steepness"? Step a little to the right by `h`
(the green **run**), see how much the height changes (the pink **rise**):

```
slope ≈ rise / run = (f(x + h) − f(x)) / h
```

The grey line through both points is a rough version of the tangent. Press
**LEFT** to shrink `h`: the grey line closes in on the yellow one, and
"rise / run" on the right closes in on the exact slope. The value it
approaches as `h` shrinks to zero is the **derivative**, written `f'(x)`.

For simple formulas there are rules to get the derivative directly. For
`f(x) = x²` it's `f'(x) = 2x`. (Check: at `x = 2` the slope is 4.) You don't
need to memorise the rules: from lesson 02 on, the computer will work out
derivatives for us.

## 4. Gradient descent: step against the slope

```
new x = x − lr × slope
```

That one line is the whole algorithm. The minus sign makes you go *against*
the slope, so downhill. A steep slope gives a big step, a gentle slope a small
one, so the ball slows down as it reaches the bottom. `lr`, the **learning
rate**, scales every step. The side panel does this arithmetic live, and the
orange arrow shows where the next step will land. Press **SPACE** to let it run.

## Experiments

1. **Curve 1, SPACE.** The ball takes big steps at first, then smaller and
   smaller ones as the slope flattens out.
2. **Curve 1, press UP 3 times** (lr = 0.8), SPACE. The steps are so big the
   ball jumps over the bottom to the other side each time. It still gets there, zig-zagging.
3. **Press UP once more** (lr = 1.6). Every jump lands *higher* than the last:
   the ball flies off. A learning rate that's too big is a real, everyday
   problem when training LLMs.
4. **Curve 2, SPACE.** The ball settles in the right-hand valley, but the left
   one is deeper. The ball can only feel the ground under it, so it can't know.
   This is a **local minimum**. Drag the ball to the left side and try again.
5. **Curve 3.** Drag the ball to different starting points. Where it ends up
   depends on where it starts.

## How this becomes lesson 01

In lesson 01 the model has **two** knobs, `w` and `b`, instead of one `x`.
So the landscape becomes a surface (the coloured map), and the slope becomes
two slopes, one per knob: "how much does the loss change if I nudge `w`?"
and the same for `b`. Those two slopes together are called the **gradient**.
The step rule is the same, applied to each knob:

```
w = w − lr × (slope of the loss in the w direction)
b = b − lr × (slope of the loss in the b direction)
```

An LLM is the same thing with billions of knobs.
