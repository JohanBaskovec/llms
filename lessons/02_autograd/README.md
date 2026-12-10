# Lesson 02: autograd, the computer finds the slopes

Gradient descent needs one number per knob: **how much does the loss move
if I nudge this knob?** (its slope, or *grad*). In lessons 00 and 01 those
formulas were worked out by hand. For a model with a billion knobs, nobody
can do that. This lesson builds the trick that lets the computer do it:
**backpropagation**. The engine is [`common/autograd.h`](../../common/autograd.h),
about 100 lines. Every neural network library is a fancier version of it.

## 1. Big calculations are chains of tiny steps

The loss from lesson 01, for two data points, looks like one formula:

```
L = ((w·x1 + b − y1)² + (w·x2 + b − y2)²) × 0.5
```

But a computer evaluates it one tiny step at a time. Each box on screen is
one step:

```
m1 = w × x1        (multiply)
p1 = m1 + b        the prediction for point 1
e1 = p1 − y1       the error
s1 = e1²           the squared error
... same for point 2 ...
sum = s1 + s2
L   = sum × 0.5    the loss
```

Computing these left to right is the **forward pass**. Press RIGHT to watch it.

## 2. Each tiny step has an easy slope rule

"If I nudge the input by 1, how much does the output move?"

| step | nudge `a` → output moves by | in words |
|------|------------------------------|----------|
| `a + b` | 1 | passes the nudge through |
| `a − b` | 1 (and −1 for `b`) | same, but `b` pushes the other way |
| `a × b` | `b` | the **other** input |
| `a²` | `2a` | lesson 00: the slope of x² is 2x |

That's all the calculus this engine needs.

## 3. The chain rule: slopes multiply

If `L` moves 3× as much as `e`, and `e` moves 2× as much as `w`, then `L`
moves 3 × 2 = **6×** as much as `w`. Think of gears: turn `w`, `e` turns
twice as fast, `L` three times faster than `e`.

## 4. The backward pass

Every box gets a **grad** = "how much L moves per nudge of me".

1. Start at the end: `L.grad = 1` (nudge L, and L moves by the same amount).
2. Walk **right to left**. Each box hands its grad to its inputs, multiplied
   by its slope rule from the table: `input.grad += my.grad × local slope`.

Because each box's grad already means "how much L moves per nudge of me",
multiplying by the local slope gives exactly that for the input. That's the
chain rule doing its job, one box at a time.

### Worked through with the starting numbers (w = 1, b = 1)

The points are (1, 3) and (2, 5). The line `y = 1·x + 1` predicts 2 and 3,
so the errors are −1 and −2, and L = (1 + 4) × 0.5 = 2.5.

| box | rule | grad |
|-----|------|------|
| L | start | 1 |
| sum | `× 0.5`: the other input | 0.5 |
| s1, s2 | add: passes through | 0.5, 0.5 |
| e1 | square: 2 × e1 × 0.5 = 2 × (−1) × 0.5 | −1 |
| e2 | 2 × (−2) × 0.5 | −2 |
| p1, p2 | subtract (first input): passes through | −1, −2 |
| m1, m2, and b | add: passes through | −1, −2, and b gets −1 **and** −2 |
| w | multiply: the other input. From m1: x1 × −1 = −1. From m2: x2 × −2 = −4 | −5 |

`w.grad = −5`, `b.grad = −3`. Both negative: *increasing* w or b lowers the
loss. So gradient descent (`w −= lr × grad`) increases them. That's
right: the true line is `y = 2x + 1`, and we start below it.

### Why `+=`? Values used more than once

`w` is used for **both** points. Nudging `w` changes L through both paths,
so its total effect is the **sum**: −1 + −4 = −5. The same goes for `b`. Watch
the last few backward steps: the grads add up. In a real network every weight
is used for many data points, so this matters a lot.

## 5. Check it: the nudge check

Is −5 right? Use lesson 00's rise/run: nudge `w` by a tiny amount and see
how much L moves. The bottom of the screen does this live for the selected
leaf. It always matches the engine's grad. The difference: nudging needs one
extra forward pass **per knob** (a billion knobs, a billion passes), while
backprop gets **all** the grads in a single backward pass.

## 6. The engine

Open [`common/autograd.h`](../../common/autograd.h). The pieces:

- `Node`: a value, its grad, which operation made it, and which nodes went in.
- `ag_leaf`, `ag_add`, `ag_mul`, ...: build the graph *and* compute values (forward).
- `ag_backward_node`: the slope-rule table above, as a `switch`.
- `ag_backward`: set `L.grad = 1`, then walk the array **backwards**.

That last part is neat: a node is always created *after* its inputs (you
can't use a value you haven't computed yet), so walking the array in reverse
always finishes a node's grad before passing it on. No graph algorithm needed.

Compare with lesson 01's hand-written `gradient()`: `2 * err * x` is exactly
what the backward pass computes for one point, square rule (`2 × err`) times
multiply rule (`× x`). Now it's automatic.

## Experiments

1. **Step through everything** with RIGHT, reading the bottom panel each step.
   Check a few of the multiplications yourself.
2. **Click `x2`, press UP a few times.** The point moves; END to see all the
   new grads; the nudge check still matches.
3. **Press T a few times**, then **SPACE.** The grads drive w and b to the line
   through both points (w = 2, b = 1), and the loss goes to 0.
4. **Look at `y1.grad`.** Data has grads too. We don't train on them (data is
   fixed), but they tell you how much each data point "pulls" on the loss.

## Exercise

Add a new operation to the engine: `OP_CUBE` (`out = a³`). You need:
1. a builder `ag_cube`, like `ag_square`;
2. its forward rule in `ag_forward_node`;
3. its slope rule in `ag_backward_node` (the slope of a³ is 3a²).

Then change the lesson to use the cube of the error instead of the square,
and check with the nudge check that your slope rule is right.

**Next:** with autograd doing the slopes, we can build models far too
complicated to differentiate by hand: a real neural network (lesson 03).
