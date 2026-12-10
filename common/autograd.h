// autograd.h - a tiny automatic differentiation engine ("autograd").
//
// THE PROBLEM. Gradient descent needs the slope of the loss for every knob.
// In lessons 00 and 01 we worked those formulas out by hand. With a billion
// knobs that's impossible. We want the computer to do it.
//
// THE IDEA. Any calculation, however big, is a chain of tiny steps: one
// addition, one multiplication, one square... Each tiny step has a slope
// rule that's easy:
//
//     out = a + b    nudge a by 1 -> out moves by 1        (slope 1)
//     out = a - b    nudge b by 1 -> out moves by -1       (slope -1)
//     out = a * b    nudge a by 1 -> out moves by b        (slope = the other input)
//     out = a^2      nudge a by 1 -> out moves by 2a       (lesson 00: slope of x^2 is 2x)
//
// And the CHAIN RULE says slopes multiply along a chain: if L moves 3x as
// fast as e, and e moves 2x as fast as w, then L moves 3*2 = 6x as fast as w.
// (Like gears: turn w, e turns twice as fast, L turns three times faster still.)
//
// So we:
//   1. FORWARD pass: compute every step's value, from inputs to the loss L.
//      We record each step as a Node in a list: what operation, which inputs.
//   2. BACKWARD pass: walk the list in reverse. Each node knows how much L
//      changes when it is nudged (its "grad"). It hands that back to its
//      inputs, multiplied by its own little slope rule.
//
// At the end, every node's grad is dL/d(node): "if I nudge this, how much
// does L move?" For the knobs, that's exactly what gradient descent needs.
// This is BACKPROPAGATION, and it's how every neural network is trained.

#ifndef AUTOGRAD_H
#define AUTOGRAD_H

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

typedef enum { OP_LEAF, OP_ADD, OP_SUB, OP_MUL, OP_SQUARE, OP_TANH, OP_RELU } Op;

typedef struct {
    double val;    // the value, computed by the forward pass
    double grad;   // dL/d(this node), computed by the backward pass
    Op op;         // how this node was made (OP_LEAF: an input, not computed)
    int a, b;      // indices of its inputs (-1 if none)
    char name[16]; // for display only
} Node;

// All nodes live in one growing array. A node always comes AFTER its inputs
// (you can't use a value before computing it), which will make the backward
// pass trivially simple. Nodes refer to each other by index.
typedef struct {
    Node *n;
    int count, cap;
} Graph;

static inline int ag_push(Graph *g, Op op, int a, int b, double val, const char *name) {
    if (g->count == g->cap) {
        g->cap = g->cap ? g->cap * 2 : 64;
        g->n = (Node *)realloc(g->n, sizeof(Node) * (size_t)g->cap);
    }
    Node *nd = &g->n[g->count];
    nd->val = val; nd->grad = 0; nd->op = op; nd->a = a; nd->b = b;
    if (name) snprintf(nd->name, sizeof nd->name, "%s", name);
    else nd->name[0] = 0; // big graphs skip names: snprintf on every node is slow
    return g->count++;
}

static inline void ag_clear(Graph *g) { g->count = 0; }
// Throw away every node from index `count` on (keep the first `count`, e.g. the
// model's parameters, and rebuild the rest of the calculation from there).
static inline void ag_truncate(Graph *g, int count) { g->count = count; }
static inline void ag_free(Graph *g) { free(g->n); g->n = NULL; g->count = g->cap = 0; }

// ---- Building the graph (this also computes values: the forward pass) ----
static inline int ag_leaf(Graph *g, double v, const char *name) { return ag_push(g, OP_LEAF, -1, -1, v, name); }
static inline int ag_add(Graph *g, int a, int b, const char *name) { return ag_push(g, OP_ADD, a, b, g->n[a].val + g->n[b].val, name); }
static inline int ag_sub(Graph *g, int a, int b, const char *name) { return ag_push(g, OP_SUB, a, b, g->n[a].val - g->n[b].val, name); }
static inline int ag_mul(Graph *g, int a, int b, const char *name) { return ag_push(g, OP_MUL, a, b, g->n[a].val * g->n[b].val, name); }
static inline int ag_square(Graph *g, int a, const char *name) { return ag_push(g, OP_SQUARE, a, -1, g->n[a].val * g->n[a].val, name); }
// Activation functions (lesson 03): "squash" a value in a non-straight way.
static inline int ag_tanh(Graph *g, int a, const char *name) { return ag_push(g, OP_TANH, a, -1, tanh(g->n[a].val), name); }
static inline int ag_relu(Graph *g, int a, const char *name) { return ag_push(g, OP_RELU, a, -1, g->n[a].val > 0 ? g->n[a].val : 0, name); }

// ---- Forward: recompute one node's value from its inputs ----
static inline void ag_forward_node(Graph *g, int i) {
    Node *n = &g->n[i];
    double a = n->a >= 0 ? g->n[n->a].val : 0, b = n->b >= 0 ? g->n[n->b].val : 0;
    switch (n->op) {
    case OP_LEAF:   break;               // inputs keep whatever value they were given
    case OP_ADD:    n->val = a + b; break;
    case OP_SUB:    n->val = a - b; break;
    case OP_MUL:    n->val = a * b; break;
    case OP_SQUARE: n->val = a * a; break;
    case OP_TANH:   n->val = tanh(a); break;
    case OP_RELU:   n->val = a > 0 ? a : 0; break;
    }
}

// Recompute everything, in order (inputs first). Use this after changing a leaf.
static inline void ag_forward(Graph *g) {
    for (int i = 0; i < g->count; i++) ag_forward_node(g, i);
}

// ---- Backward: hand node i's grad back to its inputs ----
// Each input receives: (this node's grad) x (the local slope of this step).
// That multiplication IS the chain rule.
// We use += because one value can feed several later steps (w is used for
// every data point): its total effect on L is the SUM over all those paths.
static inline void ag_backward_node(Graph *g, int i) {
    Node *n = &g->n[i];
    double out_grad = n->grad;
    switch (n->op) {
    case OP_LEAF: break; // nothing further back
    case OP_ADD:
        g->n[n->a].grad += 1.0 * out_grad;
        g->n[n->b].grad += 1.0 * out_grad;
        break;
    case OP_SUB:
        g->n[n->a].grad += 1.0 * out_grad;
        g->n[n->b].grad += -1.0 * out_grad;
        break;
    case OP_MUL:
        g->n[n->a].grad += g->n[n->b].val * out_grad; // slope wrt a is b
        g->n[n->b].grad += g->n[n->a].val * out_grad; // slope wrt b is a
        break;
    case OP_SQUARE:
        g->n[n->a].grad += 2.0 * g->n[n->a].val * out_grad;
        break;
    case OP_TANH: // slope of tanh(a) is 1 - tanh(a)^2, and tanh(a) is our own value
        g->n[n->a].grad += (1.0 - n->val * n->val) * out_grad;
        break;
    case OP_RELU: // slope 1 where it lets the value through, 0 where it blocks it
        g->n[n->a].grad += (n->val > 0 ? 1.0 : 0.0) * out_grad;
        break;
    }
}

// Full backward pass from `root` (normally the loss).
// Because every node comes after its inputs in the array, walking the array
// BACKWARDS guarantees a node's grad is complete before we pass it on.
static inline void ag_backward(Graph *g, int root) {
    for (int i = 0; i < g->count; i++) g->n[i].grad = 0;
    g->n[root].grad = 1.0; // dL/dL = 1: nudge L, and L moves by exactly that
    for (int i = root; i >= 0; i--) ag_backward_node(g, i);
}

#endif
