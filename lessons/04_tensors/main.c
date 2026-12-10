// Lesson 04 - Tensors: a whole layer in one operation.
//
// Same network as lesson 03 (2 inputs -> 16 -> 16 -> 1, tanh), same spiral,
// same loss, same gradient descent. What changes is HOW we compute it:
//
//   Lesson 03 (common/autograd.h): one box per number.
//       ~130,000 boxes per training step, each built and walked separately.
//   Lesson 04 (common/tensor.h):   one box per GRID of numbers.
//       17 boxes per training step. A layer for all 200 points is one matmul.
//
// Left: the matrix multiplication of one layer, for 8 of the points. Hover
// an output cell to see which row and column produce it.
// Right: both engines train the same network from the same starting
// weights, each given the same computer time per frame. Watch which one
// gets further.
//
// Controls:
//   1 2 3      which layer to show on the left
//   mouse      hover an output cell
//   SPACE      pause / resume training
//   R          restart both from new random weights
//   ESC        quit

#include <SDL3/SDL.h>
#define SDL_MAIN_USE_CALLBACKS 1
#include <SDL3/SDL_main.h>
#include "viz.h"
#include "autograd.h"
#include "tensor.h"

#define WIN_W 1280
#define WIN_H 720
#define N_POINTS 200
#define H 16
#define N_SHOW 8
#define HEAT_RES 96
#define RANGE 1.2f
#define LR 0.1f
#define BUDGET_NS 5000000ULL // computer time each engine gets per frame
#define MAX_HIST 2048
#define CS 12                // matrix cell size in pixels

// ---------------------------------------------------------------------------
// Data: the spiral from lesson 03
// ---------------------------------------------------------------------------
static float DX[N_POINTS][2], DT[N_POINTS];

static void make_spiral(Rng *r) {
    for (int i = 0; i < N_POINTS; i++) {
        float cls = (i % 2) ? 1.0f : -1.0f, t = rng_uniform(r, 0, 1);
        float a = t * 3.0f * 3.14159265f + (cls > 0 ? 0 : 3.14159265f), rad = 0.08f + 0.92f * t;
        DX[i][0] = rad * cosf(a) + 0.03f * rng_normal(r);
        DX[i][1] = rad * sinf(a) + 0.03f * rng_normal(r);
        DT[i] = cls;
    }
}

// The network's weights, in plain arrays (for starting both engines the same
// way, and for drawing). W[l] is [inputs x neurons]: one column per neuron.
static const int LIN[3] = { 2, H, H }, LOUT[3] = { H, H, 1 };
typedef struct { float W1[2 * H], b1[H], W2[H * H], b2[H], W3[H], b3[1]; } Weights;
static float *wmat(Weights *w, int l) { return l == 0 ? w->W1 : l == 1 ? w->W2 : w->W3; }
static float *wbias(Weights *w, int l) { return l == 0 ? w->b1 : l == 1 ? w->b2 : w->b3; }

// Plain forward pass for drawing. Fills acts[l] (l = 0: inputs) if given.
static float eval(Weights *w, float x, float y, float acts[4][H]) {
    float in[H] = { x, y }, out[H];
    if (acts) { acts[0][0] = x; acts[0][1] = y; }
    for (int l = 0; l < 3; l++) {
        float *W = wmat(w, l), *b = wbias(w, l);
        for (int j = 0; j < LOUT[l]; j++) {
            float s = b[j];
            for (int i = 0; i < LIN[l]; i++) s += in[i] * W[i * LOUT[l] + j];
            out[j] = l < 2 ? tanhf(s) : s;
        }
        memcpy(in, out, sizeof(float) * (size_t)LOUT[l]);
        if (acts) memcpy(acts[l + 1], out, sizeof(float) * (size_t)LOUT[l]);
    }
    return in[0];
}

// ---------------------------------------------------------------------------
// Engine 1: lesson 03's scalar autograd (one node per number)
// ---------------------------------------------------------------------------
static Graph sg;
static int s_pstart[3], s_P, s_nodes;

static int swidx(int l, int j, int i) { return s_pstart[l] + j * (LIN[l] + 1) + i; } // i == LIN[l]: bias

static void scalar_init(Weights *w) {
    ag_clear(&sg);
    for (int l = 0; l < 3; l++) {
        s_pstart[l] = sg.count;
        for (int j = 0; j < LOUT[l]; j++) {
            for (int i = 0; i < LIN[l]; i++) ag_leaf(&sg, wmat(w, l)[i * LOUT[l] + j], NULL);
            ag_leaf(&sg, wbias(w, l)[j], NULL);
        }
    }
    s_P = sg.count;
}

static double scalar_step(void) {
    ag_truncate(&sg, s_P);
    int total = -1;
    for (int p = 0; p < N_POINTS; p++) {
        int in[H], out[H];
        in[0] = ag_leaf(&sg, DX[p][0], NULL);
        in[1] = ag_leaf(&sg, DX[p][1], NULL);
        for (int l = 0; l < 3; l++) {
            for (int j = 0; j < LOUT[l]; j++) {
                int s = swidx(l, j, LIN[l]);
                for (int i = 0; i < LIN[l]; i++) s = ag_add(&sg, s, ag_mul(&sg, swidx(l, j, i), in[i], NULL), NULL);
                out[j] = l < 2 ? ag_tanh(&sg, s, NULL) : s;
            }
            memcpy(in, out, sizeof(int) * (size_t)LOUT[l]);
        }
        int sq = ag_square(&sg, ag_sub(&sg, in[0], ag_leaf(&sg, DT[p], NULL), NULL), NULL);
        total = total < 0 ? sq : ag_add(&sg, total, sq, NULL);
    }
    int loss = ag_mul(&sg, total, ag_leaf(&sg, 1.0 / N_POINTS, NULL), NULL);
    ag_backward(&sg, loss);
    for (int p = 0; p < s_P; p++) sg.n[p].val -= LR * sg.n[p].grad;
    s_nodes = sg.count;
    return sg.n[loss].val;
}

static void scalar_weights(Weights *w) {
    for (int l = 0; l < 3; l++)
        for (int j = 0; j < LOUT[l]; j++) {
            for (int i = 0; i < LIN[l]; i++) wmat(w, l)[i * LOUT[l] + j] = (float)sg.n[swidx(l, j, i)].val;
            wbias(w, l)[j] = (float)sg.n[swidx(l, j, LIN[l])].val;
        }
}

// ---------------------------------------------------------------------------
// Engine 2: tensor autograd (one node per grid). Compare how short this is.
// ---------------------------------------------------------------------------
static TGraph tg;
enum { TW1, TB1, TW2, TB2, TW3, TB3, TX, TT, T_KEEP }; // parameters, inputs and targets stay
static int t_nodes;

static void tensor_init(Weights *w) {
    tg_truncate(&tg, 0);
    for (int l = 0; l < 3; l++) {
        int W = tg_leaf(&tg, LIN[l], LOUT[l]), b = tg_leaf(&tg, 1, LOUT[l]);
        memcpy(tg.t[W].val, wmat(w, l), sizeof(float) * (size_t)(LIN[l] * LOUT[l]));
        memcpy(tg.t[b].val, wbias(w, l), sizeof(float) * (size_t)LOUT[l]);
    }
    int X = tg_leaf(&tg, N_POINTS, 2), T = tg_leaf(&tg, N_POINTS, 1);
    memcpy(tg.t[X].val, DX, sizeof DX);
    memcpy(tg.t[T].val, DT, sizeof DT);
}

static double tensor_step(void) {
    tg_truncate(&tg, T_KEEP);
    int h1 = tg_tanh(&tg, tg_add_row(&tg, tg_matmul(&tg, TX, TW1), TB1)); // layer 1, all 200 points
    int h2 = tg_tanh(&tg, tg_add_row(&tg, tg_matmul(&tg, h1, TW2), TB2)); // layer 2
    int score = tg_add_row(&tg, tg_matmul(&tg, h2, TW3), TB3);            // output
    int loss = tg_mse(&tg, score, TT);
    tg_backward(&tg, loss);
    for (int p = TW1; p <= TB3; p++) tg_step(&tg, p, LR);
    t_nodes = tg.count;
    return tg.t[loss].val[0];
}

static void tensor_weights(Weights *w) {
    for (int l = 0; l < 3; l++) {
        memcpy(wmat(w, l), tg.t[TW1 + 2 * l].val, sizeof(float) * (size_t)(LIN[l] * LOUT[l]));
        memcpy(wbias(w, l), tg.t[TB1 + 2 * l].val, sizeof(float) * (size_t)LOUT[l]);
    }
}

// ---------------------------------------------------------------------------
// The race: each engine trains for BUDGET_NS per frame
// ---------------------------------------------------------------------------
typedef struct {
    int steps;
    Uint64 ns;     // computer time spent training
    double loss;
    int n_hist, stride, pending;
    float hist_t[MAX_HIST], hist_l[MAX_HIST];
    SDL_Texture *heat;
} Racer;

static void race(Racer *r, double (*step)(void)) {
    Uint64 t0 = SDL_GetTicksNS(), now;
    do { r->loss = step(); r->steps++; now = SDL_GetTicksNS(); } while (now - t0 < BUDGET_NS);
    r->ns += now - t0;
    if (++r->pending >= r->stride) {
        r->pending = 0;
        if (r->n_hist == MAX_HIST) {
            for (int k = 0; k < MAX_HIST / 2; k++) { r->hist_t[k] = r->hist_t[2 * k]; r->hist_l[k] = r->hist_l[2 * k]; }
            r->n_hist = MAX_HIST / 2;
            r->stride *= 2;
        }
        r->hist_t[r->n_hist] = (float)(r->ns / 1e9);
        r->hist_l[r->n_hist] = (float)r->loss;
        r->n_hist++;
    }
}

// ---------------------------------------------------------------------------
// App state
// ---------------------------------------------------------------------------
static const uint8_t ORANGE[3] = { 255, 150, 50 }, BLUE[3] = { 60, 140, 255 }, DARK[3] = { 26, 26, 34 };

static struct {
    SDL_Window *win;
    SDL_Renderer *ren;
    VizArgs args;
    int frame;
    Rng rng;
    Racer sc, te;
    int layer;     // 0..2, shown on the left
    bool paused;
    float mx, my;  // mouse
    int show_idx[N_SHOW];
} app;

static void restart(void) {
    Weights w;
    for (int l = 0; l < 3; l++) {
        float a = sqrtf(6.0f / (float)(LIN[l] + LOUT[l]));
        for (int k = 0; k < LIN[l] * LOUT[l]; k++) wmat(&w, l)[k] = rng_uniform(&app.rng, -a, a);
        for (int k = 0; k < LOUT[l]; k++) wbias(&w, l)[k] = 0;
    }
    scalar_init(&w);
    tensor_init(&w);
    SDL_Texture *h1 = app.sc.heat, *h2 = app.te.heat;
    memset(&app.sc, 0, sizeof app.sc);
    memset(&app.te, 0, sizeof app.te);
    app.sc.heat = h1; app.te.heat = h2;
    app.sc.stride = app.te.stride = 1;
}

static void diverge(float v, float strength, uint8_t *c) {
    if (v > 1) v = 1;
    if (v < -1) v = -1;
    const uint8_t *to = v > 0 ? ORANGE : BLUE;
    float t = fabsf(v) * strength;
    for (int k = 0; k < 3; k++) c[k] = (uint8_t)(DARK[k] + (to[k] - DARK[k]) * t);
}

static void update_heat(SDL_Texture *tex, Weights *w) {
    static uint8_t px[HEAT_RES * HEAT_RES * 4];
    static float sc[HEAT_RES][HEAT_RES];
    for (int j = 0; j < HEAT_RES; j++)
        for (int i = 0; i < HEAT_RES; i++)
            sc[j][i] = tanhf(eval(w, -RANGE + 2 * RANGE * (i + 0.5f) / HEAT_RES, RANGE - 2 * RANGE * (j + 0.5f) / HEAT_RES, NULL));
    for (int j = 0; j < HEAT_RES; j++)
        for (int i = 0; i < HEAT_RES; i++) {
            uint8_t *c = &px[(j * HEAT_RES + i) * 4];
            diverge(sc[j][i], 0.55f, c);
            bool pos = sc[j][i] > 0;
            if ((i + 1 < HEAT_RES && (sc[j][i + 1] > 0) != pos) || (j + 1 < HEAT_RES && (sc[j + 1][i] > 0) != pos))
                c[0] = c[1] = c[2] = 240;
            c[3] = 255;
        }
    SDL_UpdateTexture(tex, NULL, px, HEAT_RES * 4);
}

// ---------------------------------------------------------------------------
// Drawing a matrix as a grid of coloured cells
// ---------------------------------------------------------------------------
static void draw_matrix(SDL_Renderer *r, float x, float y, int rows, int cols, const float *v, float scale,
                        int hl_row, int hl_col) {
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++) {
            uint8_t c[3];
            diverge(v[i * cols + j] / scale, 1.0f, c);
            SDL_SetRenderDrawColor(r, c[0], c[1], c[2], 255);
            SDL_FRect q = { x + j * CS, y + i * CS, CS - 1, CS - 1 };
            SDL_RenderFillRect(r, &q);
        }
    SDL_SetRenderDrawColor(r, 255, 255, 255, 255);
    if (hl_row >= 0) {
        SDL_FRect q = { x - 2, y + hl_row * CS - 2, (float)(cols * CS) + 3, CS + 3 };
        SDL_RenderRect(r, &q); q.x -= 1; q.y -= 1; q.w += 2; q.h += 2; SDL_RenderRect(r, &q);
    }
    if (hl_col >= 0) {
        SDL_FRect q = { x + hl_col * CS - 2, y - 2, CS + 3, (float)(rows * CS) + 3 };
        SDL_RenderRect(r, &q); q.x -= 1; q.y -= 1; q.w += 2; q.h += 2; SDL_RenderRect(r, &q);
    }
}

static void draw_explorer(SDL_Renderer *ren) {
    // Compute this layer for the 8 shown points, with the tensor engine's current weights.
    Weights w;
    tensor_weights(&w);
    int L = app.layer, K = LIN[L], M = LOUT[L];
    static float A[N_SHOW * H], C[N_SHOW * H], Hh[N_SHOW * H];
    for (int i = 0; i < N_SHOW; i++) {
        float acts[4][H];
        int p = app.show_idx[i];
        eval(&w, DX[p][0], DX[p][1], acts);
        for (int k = 0; k < K; k++) A[i * K + k] = acts[L][k];
        for (int j = 0; j < M; j++) {
            float s = wbias(&w, L)[j];
            for (int k = 0; k < K; k++) s += acts[L][k] * wmat(&w, L)[k * M + j];
            C[i * M + j] = s;
            Hh[i * M + j] = acts[L + 1][j];
        }
    }

    // Layout: B above C, A to the left of C, so a row of A lines up with a
    // row of C, and a column of B with a column of C.
    float cx = 250, cy = 330;
    float ax = cx - 18 - K * CS, bx = cx, by = cy - 30 - K * CS, hx = cx + M * CS + 60;
    float biasy = cy - 22;

    // Which output cell? The one under the mouse, or cycle through them.
    int hi = -1, hj = -1;
    for (int pass = 0; pass < 2 && hi < 0; pass++) {
        float ox = pass == 0 ? cx : hx;
        if (app.mx >= ox && app.mx < ox + M * CS && app.my >= cy && app.my < cy + N_SHOW * CS) {
            hi = (int)((app.my - cy) / CS); hj = (int)((app.mx - ox) / CS);
        }
    }
    if (hi < 0) { int t = (app.frame / 24) % (N_SHOW * M); hi = t / M; hj = t % M; }

    static const char *IN_NAMES[3] = { "inputs (x, y)", "layer 1 outputs", "layer 2 outputs" };
    static const char *OUT_NAMES[3] = { "layer 1 outputs", "layer 2 outputs", "scores" };
    SDL_SetRenderDrawColor(ren, 220, 220, 230, 255);
    viz_text2(ren, 30, 14, "Lesson 04: tensors");
    SDL_SetRenderDrawColor(ren, 150, 150, 165, 255);
    viz_text(ren, 30, 44, "Layer %d as ONE matrix multiplication, for 8 of the points (keys 1 2 3).", L + 1);

    draw_matrix(ren, ax, cy, N_SHOW, K, A, 1.2f, hi, -1);
    draw_matrix(ren, bx, by, K, M, wmat(&w, L), 1.5f, -1, hj);
    draw_matrix(ren, bx, biasy, 1, M, wbias(&w, L), 1.5f, -1, hj);
    draw_matrix(ren, cx, cy, N_SHOW, M, C, 2.0f, -1, -1);
    if (L < 2) draw_matrix(ren, hx, cy, N_SHOW, M, Hh, 1.0f, -1, -1);
    SDL_SetRenderDrawColor(ren, 255, 255, 255, 255);
    for (int k = 0; k < 3; k++) { // the chosen cell
        SDL_FRect q = { cx + hj * CS - 2 - k, cy + hi * CS - 2 - k, CS + 3 + 2 * k, CS + 3 + 2 * k };
        SDL_RenderRect(ren, &q);
        if (L < 2) { q.x += hx - cx; SDL_RenderRect(ren, &q); }
    }

    // Labels.
    SDL_SetRenderDrawColor(ren, 200, 200, 215, 255);
    viz_text(ren, ax, cy - 14, "A");
    float ar = ax + K * CS; // labels under A are right-aligned to it, so they never run into C's
    char dims[16];
    snprintf(dims, sizeof dims, "[8 x %d]", K);
    viz_text(ren, ar - 8 * (float)strlen(dims), cy + N_SHOW * CS + 6, "%s", dims);
    SDL_SetRenderDrawColor(ren, 150, 150, 165, 255);
    viz_text(ren, ar - 8 * (float)strlen(IN_NAMES[L]), cy + N_SHOW * CS + 20, "%s", IN_NAMES[L]);
    viz_text(ren, ar - 8 * 15, cy + N_SHOW * CS + 32, "1 row per point");
    SDL_SetRenderDrawColor(ren, 200, 200, 215, 255);
    viz_text(ren, 30, by + K * CS / 2 - 12, "B: weights W%d", L + 1);
    SDL_SetRenderDrawColor(ren, 150, 150, 165, 255);
    viz_text(ren, 30, by + K * CS / 2, "[%d x %d]", K, M);
    viz_text(ren, 30, by + K * CS / 2 + 12, "1 column per");
    viz_text(ren, 30, by + K * CS / 2 + 24, "neuron");
    viz_text(ren, bx - 16 - 8 * 8, biasy + 2, "+ bias");
    SDL_SetRenderDrawColor(ren, 200, 200, 215, 255);
    viz_text(ren, cx, cy + N_SHOW * CS + 6, "C = A x B + bias");
    if (L < 2) {
        viz_text(ren, hx, cy + N_SHOW * CS + 6, "tanh(C)");
        SDL_SetRenderDrawColor(ren, 150, 150, 165, 255);
        viz_text(ren, hx, cy + N_SHOW * CS + 20, "%s", OUT_NAMES[L]);
        SDL_SetRenderDrawColor(ren, 200, 200, 215, 255);
        viz_arrow(ren, cx + M * CS + 10, cy + N_SHOW * CS / 2, hx - 10, cy + N_SHOW * CS / 2, 8);
        viz_text(ren, cx + M * CS + 14, cy + N_SHOW * CS / 2 - 16, "tanh");
    } else {
        SDL_SetRenderDrawColor(ren, 150, 150, 165, 255);
        viz_text(ren, cx + 20, cy + 8, "<- the 8 scores");
        viz_text(ren, cx + 20, cy + 22, "   (+ orange, - blue)");
    }

    // The arithmetic for the chosen cell.
    float ty = 478;
    SDL_SetRenderDrawColor(ren, 255, 255, 255, 255);
    viz_text(ren, 30, ty, "C[%d][%d] = row %d of A  times  column %d of B: %d products, added up, plus the bias", hi, hj, hi, hj, K);
    char buf[256];
    int len = 0;
    for (int k = 0; k < K; k++) {
        if (K > 3 && k == 2) { len += snprintf(buf + len, sizeof buf - (size_t)len, " + ..."); k = K - 2; continue; }
        len += snprintf(buf + len, sizeof buf - (size_t)len, "%s(%.2f)(%.2f)", k ? " + " : "= ", A[hi * K + k], wmat(&w, L)[k * M + hj]);
    }
    snprintf(buf + len, sizeof buf - (size_t)len, " + %.2f = %.3f", wbias(&w, L)[hj], C[hi * M + hj]);
    SDL_SetRenderDrawColor(ren, 210, 210, 220, 255);
    viz_text(ren, 30, ty + 16, "%s", buf);
    if (L < 2) viz_text(ren, 30, ty + 32, "then tanh(%.3f) = %.3f: neuron %d's output for point %d", C[hi * M + hj], Hh[hi * M + hj], hj, hi);
    else viz_text(ren, 30, ty + 32, "this is the score for point %d: %s", hi, C[hi] > 0 ? "orange" : "blue");

    SDL_SetRenderDrawColor(ren, 150, 150, 165, 255);
    float ey = 538;
    viz_text(ren, 30, ey,       "A tensor is a grid of numbers. With one point per row of A and one neuron per");
    viz_text(ren, 30, ey + 14,  "column of B, each cell of C is one neuron's weighted sum for one point.");
    viz_text(ren, 30, ey + 28,  "So a whole layer, for every point at once, is ONE operation: C = A x B.");
    viz_text(ren, 30, ey + 50,  "The engine (common/tensor.h) works on whole grids: 17 boxes per training step");
    viz_text(ren, 30, ey + 64,  "instead of ~130,000. The slope rule for C = A x B is lesson 02's 'the slope of a");
    viz_text(ren, 30, ey + 78,  "product is the other input', done for every product at once:");
    SDL_SetRenderDrawColor(ren, 255, 110, 200, 255);
    viz_text(ren, 30, ey + 96,  "    dA = dC x B^T        dB = A^T x dC        (^T = flip rows and columns)");
    SDL_SetRenderDrawColor(ren, 150, 150, 165, 255);
    viz_text(ren, 30, ey + 122, "1 2 3 layer   mouse: hover a cell   SPACE pause   R restart");
}

static void draw_racer(SDL_Renderer *ren, Racer *r, float x, const char *title, const char *sub, int nodes, bool mark) {
    Plot p = { { x, 80, 250, 250 }, -RANGE, RANGE, -RANGE, RANGE };
    SDL_SetRenderDrawColor(ren, 220, 220, 230, 255);
    viz_text(ren, x, 52, "%s", title);
    SDL_SetRenderDrawColor(ren, 150, 150, 165, 255);
    viz_text(ren, x, 64, "%s", sub);
    SDL_RenderTexture(ren, r->heat, NULL, &p.rect);
    SDL_SetRenderDrawColor(ren, 90, 90, 110, 255);
    SDL_RenderRect(ren, &p.rect);
    for (int i = 0; i < N_POINTS; i++) {
        SDL_SetRenderDrawColor(ren, 10, 10, 14, 255);
        plot_point(ren, &p, DX[i][0], DX[i][1], 6);
        const uint8_t *c = DT[i] > 0 ? ORANGE : BLUE;
        SDL_SetRenderDrawColor(ren, c[0], c[1], c[2], 255);
        plot_point(ren, &p, DX[i][0], DX[i][1], 4);
    }
    if (mark) // the 8 points shown in the matrices, numbered by their row
        for (int k = 0; k < N_SHOW; k++) {
            int i = app.show_idx[k];
            float sx = plot_sx(&p, DX[i][0]), sy = plot_sy(&p, DX[i][1]);
            SDL_SetRenderDrawColor(ren, 255, 255, 255, 255);
            SDL_FRect q = { sx - 4, sy - 4, 8, 8 };
            SDL_RenderRect(ren, &q);
            viz_text(ren, sx + 5, sy - 10, "%d", k);
        }
    double secs = r->ns / 1e9;
    SDL_SetRenderDrawColor(ren, 220, 220, 230, 255);
    viz_text(ren, x, 340, "steps         %d", r->steps);
    viz_text(ren, x, 354, "steps/second  %.0f", secs > 0 ? r->steps / secs : 0);
    viz_text(ren, x, 368, "loss          %.4f", r->loss);
    viz_text(ren, x, 382, "boxes/step    %d", nodes);
}

// ---------------------------------------------------------------------------
// App callbacks
// ---------------------------------------------------------------------------
SDL_AppResult SDL_AppInit(void **appstate, int argc, char **argv) {
    (void)appstate;
    app.args = viz_parse_args(argc, argv);
    if (!SDL_Init(SDL_INIT_VIDEO)) { SDL_Log("SDL_Init: %s", SDL_GetError()); return SDL_APP_FAILURE; }
    if (!SDL_CreateWindowAndRenderer("Lesson 04 - tensors", WIN_W, WIN_H, SDL_WINDOW_RESIZABLE, &app.win, &app.ren)) {
        SDL_Log("window: %s", SDL_GetError()); return SDL_APP_FAILURE;
    }
    SDL_SetRenderLogicalPresentation(app.ren, WIN_W, WIN_H, SDL_LOGICAL_PRESENTATION_LETTERBOX);
    SDL_SetRenderVSync(app.ren, 1);
    SDL_SetRenderDrawBlendMode(app.ren, SDL_BLENDMODE_BLEND);
    app.sc.heat = SDL_CreateTexture(app.ren, SDL_PIXELFORMAT_RGBA32, SDL_TEXTUREACCESS_STREAMING, HEAT_RES, HEAT_RES);
    app.te.heat = SDL_CreateTexture(app.ren, SDL_PIXELFORMAT_RGBA32, SDL_TEXTUREACCESS_STREAMING, HEAT_RES, HEAT_RES);
    SDL_SetTextureScaleMode(app.sc.heat, SDL_SCALEMODE_LINEAR);
    SDL_SetTextureScaleMode(app.te.heat, SDL_SCALEMODE_LINEAR);
    app.rng = (Rng){ 0xC0FFEEULL };
    make_spiral(&app.rng);
    for (int k = 0; k < N_SHOW; k++) app.show_idx[k] = k * (N_POINTS / N_SHOW) + (k % 2); // a mix of both colours
    app.layer = 1;
    app.mx = app.my = -1;
    for (int i = 1; i + 1 < argc; i++) if (!strcmp(argv[i], "--layer")) app.layer = atoi(argv[i + 1]) - 1;
    restart();
    return SDL_APP_CONTINUE;
}

SDL_AppResult SDL_AppEvent(void *appstate, SDL_Event *e) {
    (void)appstate;
    SDL_ConvertEventToRenderCoordinates(app.ren, e);
    if (e->type == SDL_EVENT_QUIT) return SDL_APP_SUCCESS;
    if (e->type == SDL_EVENT_MOUSE_MOTION) { app.mx = e->motion.x; app.my = e->motion.y; }
    if (e->type == SDL_EVENT_KEY_DOWN) {
        switch (e->key.key) {
        case SDLK_ESCAPE: return SDL_APP_SUCCESS;
        case SDLK_1: case SDLK_2: case SDLK_3: app.layer = (int)(e->key.key - SDLK_1); break;
        case SDLK_SPACE: app.paused = !app.paused; break;
        case SDLK_R: restart(); break;
        default: break;
        }
    }
    return SDL_APP_CONTINUE;
}

SDL_AppResult SDL_AppIterate(void *appstate) {
    (void)appstate;
    SDL_Renderer *ren = app.ren;
    if (!app.paused) { race(&app.sc, scalar_step); race(&app.te, tensor_step); }
    if (app.frame % 3 == 0) {
        Weights w;
        scalar_weights(&w); update_heat(app.sc.heat, &w);
        tensor_weights(&w); update_heat(app.te.heat, &w);
    }

    SDL_SetRenderDrawColor(ren, 18, 18, 24, 255);
    SDL_RenderClear(ren);
    draw_explorer(ren);

    // The race.
    SDL_SetRenderDrawColor(ren, 220, 220, 230, 255);
    viz_text(ren, 700, 14, "Same network, same starting weights, same computer time per frame:");
    SDL_SetRenderDrawColor(ren, 150, 150, 165, 255);
    viz_text(ren, 700, 28, "only the engine differs.");
    draw_racer(ren, &app.sc, 700, "Lesson 03's engine", "one box per number", s_nodes, false);
    draw_racer(ren, &app.te, 990, "Tensor engine", "one box per grid", t_nodes, true);
    double rs = app.sc.ns ? app.sc.steps / (app.sc.ns / 1e9) : 0, rt = app.te.ns ? app.te.steps / (app.te.ns / 1e9) : 0;
    if (rs > 0) {
        SDL_SetRenderDrawColor(ren, 255, 210, 80, 255);
        viz_text2(ren, 700, 408, "Tensor engine: %.0fx faster", rt / rs);
    }

    // Loss against computer time, both engines.
    float tmax = (float)(fmax(app.sc.ns, app.te.ns) / 1e9);
    Plot lp = { { 700, 470, 550, 200 }, 0, tmax > 0.01f ? tmax : 0.01f, -2.5f, 0.2f };
    plot_frame(ren, &lp, NULL, "computer time (s)", NULL);
    SDL_SetRenderDrawColor(ren, 150, 150, 165, 255);
    viz_text(ren, 700, 452, "loss (log scale) against computer time");
    Racer *rs_[2] = { &app.sc, &app.te };
    for (int k = 0; k < 2; k++) {
        Racer *r = rs_[k];
        if (k == 0) SDL_SetRenderDrawColor(ren, 160, 160, 200, 255); else SDL_SetRenderDrawColor(ren, 255, 210, 80, 255);
        for (int i = 1; i < r->n_hist; i++)
            plot_line(ren, &lp, r->hist_t[i - 1], log10f(r->hist_l[i - 1]), r->hist_t[i], log10f(r->hist_l[i]));
    }
    SDL_SetRenderDrawColor(ren, 160, 160, 200, 255);
    viz_text(ren, 712, 636, "lesson 03's engine");
    SDL_SetRenderDrawColor(ren, 255, 210, 80, 255);
    viz_text(ren, 712, 650, "tensor engine");

    bool done = viz_maybe_screenshot(ren, &app.args, app.frame++);
    SDL_RenderPresent(ren);
    return done ? SDL_APP_SUCCESS : SDL_APP_CONTINUE;
}

void SDL_AppQuit(void *appstate, SDL_AppResult result) {
    (void)appstate; (void)result;
    SDL_DestroyTexture(app.sc.heat);
    SDL_DestroyTexture(app.te.heat);
    ag_free(&sg);
    tg_free(&tg);
}
