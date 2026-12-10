// tensor.h - autograd on whole grids of numbers ("tensors").
//
// Lesson 02's engine has one Node per number. A network layer with 16
// neurons and 200 data points needs thousands of nodes, rebuilt every step.
// That's clear but slow: most of the time goes into bookkeeping, not maths.
//
// The fix: let each node hold a whole GRID of numbers (a matrix, or more
// generally a TENSOR). One node can then be "the outputs of all 16 neurons
// for all 200 points", and a whole layer is ONE operation:
//
//      C = A x B          (matrix multiplication, "matmul")
//
//      A: the inputs,  one row per data point      [points x inputs]
//      B: the weights, one column per neuron       [inputs x neurons]
//      C: the outputs, one row per point,
//                      one column per neuron       [points x neurons]
//
//      C[i][j] = A[i][0]*B[0][j] + A[i][1]*B[1][j] + ...
//              = "neuron j's weighted sum, for point i"
//
// Same forward/backward idea as lesson 02, but each slope rule now works on
// a whole grid at once. For matmul the rule is lesson 02's "the slope of a
// product is the other input", applied to every product in the grid:
//
//      dA = dC x B^T        dB = A^T x dC        (^T: flip rows and columns)
//
// (d means grad: dA[i][k] is how much the loss moves per nudge of A[i][k].)
// This is how real libraries (PyTorch, JAX...) work, and it's what GPUs are
// built for: a matmul is millions of independent multiply-adds.

#ifndef TENSOR_H
#define TENSOR_H

#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef enum { T_LEAF, T_MATMUL, T_ADD_ROW, T_TANH, T_RELU, T_MSE, T_SOFTMAX_CE } TOp;

typedef struct {
    int rows, cols;
    float *val;   // rows*cols numbers, row by row: element (i, j) is val[i*cols + j]
    float *grad;  // same shape: d(loss)/d(each number)
    TOp op;
    int a, b;     // inputs (indices), -1 if none
} Tensor;

typedef struct {
    Tensor *t;
    int count, cap;
} TGraph;

static inline int tg_new(TGraph *g, int rows, int cols, TOp op, int a, int b) {
    if (g->count == g->cap) {
        g->cap = g->cap ? g->cap * 2 : 32;
        g->t = (Tensor *)realloc(g->t, sizeof(Tensor) * (size_t)g->cap);
    }
    Tensor *t = &g->t[g->count];
    t->rows = rows; t->cols = cols; t->op = op; t->a = a; t->b = b;
    t->val = (float *)calloc((size_t)(rows * cols), sizeof(float));
    t->grad = (float *)calloc((size_t)(rows * cols), sizeof(float));
    return g->count++;
}

// Drop every tensor from index `count` on (keep the parameters, rebuild the rest).
static inline void tg_truncate(TGraph *g, int count) {
    for (int i = count; i < g->count; i++) { free(g->t[i].val); free(g->t[i].grad); }
    if (count < g->count) g->count = count;
}
static inline void tg_free(TGraph *g) { tg_truncate(g, 0); free(g->t); g->t = NULL; g->cap = 0; }

// ---- Building (each builder also computes the values: the forward pass) ----

// An input or a parameter: a grid we fill in ourselves.
static inline int tg_leaf(TGraph *g, int rows, int cols) { return tg_new(g, rows, cols, T_LEAF, -1, -1); }

// C = A x B.  A is [n x k], B is [k x m], C is [n x m].
static inline int tg_matmul(TGraph *g, int a, int b) {
    int n = g->t[a].rows, k = g->t[a].cols, m = g->t[b].cols;
    int c = tg_new(g, n, m, T_MATMUL, a, b);
    const float *A = g->t[a].val, *B = g->t[b].val;
    float *C = g->t[c].val;
    for (int i = 0; i < n; i++)
        for (int p = 0; p < k; p++) {      // loop order chosen so memory is read in order (fast)
            float aip = A[i * k + p];
            for (int j = 0; j < m; j++) C[i * m + j] += aip * B[p * m + j];
        }
    return c;
}

// C = A + b, where b is a single row [1 x m] added to every row of A [n x m].
// (This is how each neuron's bias gets added for every data point.)
static inline int tg_add_row(TGraph *g, int a, int b) {
    int n = g->t[a].rows, m = g->t[a].cols;
    int c = tg_new(g, n, m, T_ADD_ROW, a, b);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < m; j++) g->t[c].val[i * m + j] = g->t[a].val[i * m + j] + g->t[b].val[j];
    return c;
}

// Activations, applied to every number of the grid.
static inline int tg_tanh(TGraph *g, int a) {
    int c = tg_new(g, g->t[a].rows, g->t[a].cols, T_TANH, a, -1);
    for (int i = 0; i < g->t[a].rows * g->t[a].cols; i++) g->t[c].val[i] = tanhf(g->t[a].val[i]);
    return c;
}
static inline int tg_relu(TGraph *g, int a) {
    int c = tg_new(g, g->t[a].rows, g->t[a].cols, T_RELU, a, -1);
    for (int i = 0; i < g->t[a].rows * g->t[a].cols; i++) g->t[c].val[i] = g->t[a].val[i] > 0 ? g->t[a].val[i] : 0;
    return c;
}

// Mean squared error between pred and target (same shape): a [1 x 1] loss.
static inline int tg_mse(TGraph *g, int pred, int target) {
    int c = tg_new(g, 1, 1, T_MSE, pred, target);
    int n = g->t[pred].rows * g->t[pred].cols;
    float s = 0;
    for (int i = 0; i < n; i++) { float e = g->t[pred].val[i] - g->t[target].val[i]; s += e * e; }
    g->t[c].val[0] = s / (float)n;
    return c;
}

// Softmax + cross-entropy (lesson 05): the loss for "pick one of several answers".
//   logits: [n x k], one row of k scores per example.
//   labels: [n x 1], the correct answer's index for each row (stored as a float).
// Softmax turns each row of scores into probabilities:  p_j = e^score_j / (sum of e^score)
// Cross-entropy is the average of -log(probability given to the right answer).
static inline void tg_softmax_row(const float *x, float *p, int k) {
    float m = x[0], s = 0;
    for (int j = 1; j < k; j++) if (x[j] > m) m = x[j]; // subtract the max: same result, no overflow
    for (int j = 0; j < k; j++) { p[j] = expf(x[j] - m); s += p[j]; }
    for (int j = 0; j < k; j++) p[j] /= s;
}

static inline int tg_softmax_ce(TGraph *g, int logits, int labels) {
    int c = tg_new(g, 1, 1, T_SOFTMAX_CE, logits, labels);
    int n = g->t[logits].rows, k = g->t[logits].cols;
    float p[256], loss = 0;
    for (int i = 0; i < n; i++) {
        tg_softmax_row(&g->t[logits].val[i * k], p, k);
        loss += -logf(p[(int)g->t[labels].val[i]] + 1e-12f);
    }
    g->t[c].val[0] = loss / (float)n;
    return c;
}

// ---- Backward: hand tensor i's grad back to its inputs ----
static inline void tg_backward_node(TGraph *g, int i) {
    Tensor *c = &g->t[i];
    if (c->op == T_LEAF) return;
    Tensor *A = &g->t[c->a], *B = c->b >= 0 ? &g->t[c->b] : NULL;
    const float *dC = c->grad;
    switch (c->op) {
    case T_MATMUL: {
        int n = A->rows, k = A->cols, m = B->cols;
        // dA = dC x B^T : dA[i][p] += sum over j of dC[i][j] * B[p][j]
        // dB = A^T x dC : dB[p][j] += sum over i of A[i][p] * dC[i][j]
        for (int r = 0; r < n; r++)
            for (int p = 0; p < k; p++) {
                float s = 0, arp = A->val[r * k + p];
                for (int j = 0; j < m; j++) {
                    s += dC[r * m + j] * B->val[p * m + j];
                    B->grad[p * m + j] += arp * dC[r * m + j];
                }
                A->grad[r * k + p] += s;
            }
        break;
    }
    case T_ADD_ROW: {
        int n = A->rows, m = A->cols;
        for (int r = 0; r < n; r++)
            for (int j = 0; j < m; j++) {
                A->grad[r * m + j] += dC[r * m + j];
                B->grad[j] += dC[r * m + j]; // the bias is used by every row: grads add up
            }
        break;
    }
    case T_TANH:
        for (int k = 0; k < c->rows * c->cols; k++) A->grad[k] += (1 - c->val[k] * c->val[k]) * dC[k];
        break;
    case T_RELU:
        for (int k = 0; k < c->rows * c->cols; k++) A->grad[k] += (c->val[k] > 0 ? 1.0f : 0.0f) * dC[k];
        break;
    case T_MSE: {
        int n = A->rows * A->cols;
        for (int k = 0; k < n; k++) {
            float d = 2.0f * (A->val[k] - B->val[k]) / (float)n * dC[0];
            A->grad[k] += d;
            B->grad[k] -= d;
        }
        break;
    }
    case T_SOFTMAX_CE: {
        // The slope of cross-entropy-of-softmax wrt each score is beautifully simple:
        //   (probability the model gave it) - (1 if it's the right answer, else 0)
        // Too much probability on a wrong answer: push that score down. Too little on
        // the right one: push it up. Divided by n because the loss is an average.
        int n = A->rows, k = A->cols;
        float p[256];
        for (int r = 0; r < n; r++) {
            tg_softmax_row(&A->val[r * k], p, k);
            int y = (int)B->val[r];
            for (int j = 0; j < k; j++) A->grad[r * k + j] += (p[j] - (j == y ? 1.0f : 0.0f)) / (float)n * dC[0];
        }
        break;
    }
    default: break;
    }
}

static inline void tg_backward(TGraph *g, int root) {
    for (int i = 0; i < g->count; i++)
        memset(g->t[i].grad, 0, sizeof(float) * (size_t)(g->t[i].rows * g->t[i].cols));
    g->t[root].grad[0] = 1.0f; // the loss is [1 x 1]
    for (int i = root; i >= 0; i--) tg_backward_node(g, i);
}

// Gradient descent on a parameter tensor.
static inline void tg_step(TGraph *g, int p, float lr) {
    for (int k = 0; k < g->t[p].rows * g->t[p].cols; k++) g->t[p].val[k] -= lr * g->t[p].grad[k];
}

#endif
