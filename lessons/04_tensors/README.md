# Lesson 04: tensors, a whole layer in one operation

Lesson 03's network works, but look at how: about **130,000 boxes** built
and walked on every training step, one per single multiplication or
addition. Most of the computer's time goes into bookkeeping (creating boxes,
following links between them), not into actual maths. For bigger networks
this approach is hopeless.

This lesson computes **exactly the same thing** (same network, same spiral,
same loss, same gradient descent) in a much faster way: by working on whole
grids of numbers at once.

## Grids of numbers: matrices and tensors

A **matrix** is a grid of numbers with rows and columns. A **tensor** is the
general name: a single number, a list, a grid, a stack of grids... In this
lesson every tensor is a grid.

Put the network's pieces in grids:

- **A, the inputs:** one row per data point. For layer 1, each row is a
  point's `(x, y)`, so A is `[8 x 2]` for 8 points (`[200 x 2]` for all of them).
- **B, the weights:** one column per neuron. Column `j` holds neuron `j`'s
  weights, one per input. For layer 2: 16 inputs, 16 neurons, so `[16 x 16]`.

## Matrix multiplication

`C = A × B` is defined so that:

```
C[i][j] = A[i][0]·B[0][j] + A[i][1]·B[1][j] + ... + A[i][k]·B[k][j]
        = row i of A, times column j of B, multiplied pairwise and added up
```

That's exactly "neuron `j`'s weighted sum, for point `i`". So **one matrix
multiplication computes every neuron's weighted sum for every point at
once**. Add the biases (one row, added to every row of C), apply `tanh` to
every cell, and you have a whole layer.

The left side of the screen is laid out the classic way to see this: B sits
**above** C and A sits to its **left**, so the row of A and the column of B
that make a cell of C line up with it. Hover over any cell of C and the
bottom panel does the arithmetic with the real numbers.

The whole network is now three lines (see `tensor_step()` in `main.c`):

```c
int h1    = tg_tanh(&tg, tg_add_row(&tg, tg_matmul(&tg, TX, TW1), TB1)); // layer 1, all 200 points
int h2    = tg_tanh(&tg, tg_add_row(&tg, tg_matmul(&tg, h1, TW2), TB2)); // layer 2
int score = tg_add_row(&tg, tg_matmul(&tg, h2, TW3), TB3);               // output
```

## Backward, for grids

The engine ([`common/tensor.h`](../../common/tensor.h)) works just like
lesson 02's: forward builds boxes, backward walks them in reverse, and each
box hands grads to its inputs using a slope rule. The boxes just hold grids.

The slope rule for `C = A × B` looks scary but is lesson 02's rule for
multiplication, "the slope of a product is the **other** input", applied to
every product inside the matmul:

```
dA = dC × Bᵀ        dB = Aᵀ × dC
```

(`d` means grad, and `ᵀ`, "transpose", flips a grid's rows and columns.)
Why: `A[i][p]` is multiplied by `B[p][j]` for every column `j` of C. So its
grad collects `dC[i][j] × B[p][j]` over all `j`, which is row `i` of dC times
row `p` of B, and that's one cell of `dC × Bᵀ`. Same idea for B. The `+=`
from lesson 02 (a value used many times collects all its grads) is built
into the sums.

And we checked it: the tensor engine and lesson 02's engine produce the same
grads, to 7 decimal places (the tiny difference comes from rounding).

## The race

The right side trains the same network twice, from the same starting weights,
giving each engine the same computer time every frame:

| | lesson 03's engine | tensor engine |
|---|---|---|
| boxes per step | ~130,000 | 17 |
| speed | 1× | roughly 5× to 10× faster, depending on the computer |

Same maths, so with enough time both would draw the same spiral. The
tensor engine just gets there much sooner. Watch the loss-vs-time chart: the
yellow line drops while the grey one has barely started.

On a GPU the difference would be enormous: a matmul is thousands of
independent multiply-adds, which is exactly what a GPU does in parallel.
That's why all of modern AI is written as tensor operations. An LLM is, almost
entirely, a long sequence of matrix multiplications.

## Experiments

1. **Press 1, 2, 3** to look at each layer. Layer 1's A has only 2 columns
   (`x` and `y`), so each output is just 2 products plus a bias. Layer 3 has a
   single neuron: its B is one column, and C is the 8 scores.
2. **Hover a cell of C, then find that point** on the right map (the numbered
   squares are the 8 points shown in the rows). In layer 3, a positive score
   should be on an orange point once trained.
3. **Watch the colour of B's columns.** A column is one neuron's weights.
   Big orange or blue cells are the inputs that neuron cares about most.
4. **Press R** a few times. The ratio between the two engines stays about the same.

## Exercise

Lesson 03 used `relu` as an option. `tensor.h` already has `tg_relu`: switch
the two hidden layers in `tensor_step()` to relu (and in `eval()`, used for
drawing). Does it train faster or slower than tanh on the spiral?

**Next:** with a fast engine we can handle real data. Lesson 05 recognises
handwritten digits: 784 pixels in, 10 answers out, which needs **softmax**
and **cross-entropy**, the same loss LLMs are trained with.
