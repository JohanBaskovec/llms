// Lesson 02 - Autograd: the computer finds the slopes.
//
// The engine is in common/autograd.h: read that first, it's short.
// This file shows it at work on the loss from lesson 01, with two data points:
//
//     prediction_i = w * x_i + b
//     error_i      = prediction_i - y_i
//     L            = (error_1^2 + error_2^2) * 0.5      (the average squared error)
//
// Each box on screen is one tiny step (a Node). Step through it:
//   FORWARD  (left to right): compute every value, ending with the loss L.
//   BACKWARD (right to left): compute every grad = "how much L moves if I
//            nudge this box". Each box passes its grad to its inputs,
//            multiplied by a simple local slope rule (the chain rule).
//
// Controls:
//   RIGHT / LEFT   next / previous step
//   END            jump to the end (everything computed)
//   click a leaf   select it (left column, or y1/y2); UP/DOWN or wheel changes its value
//   T              one gradient descent step using the grads (w -= lr*grad, b -= lr*grad)
//   SPACE          keep training
//   R              reset
//   ESC            quit

#include <SDL3/SDL.h>
#define SDL_MAIN_USE_CALLBACKS 1
#include <SDL3/SDL_main.h>
#include "viz.h"
#include "autograd.h"

#define WIN_W 1280
#define WIN_H 720
#define BOX_W 130
#define BOX_H 50
#define LR 0.1

// Node indices, in the order we create them (inputs always come first).
enum { X1, Y1, X2, Y2, W, B, HALF, M1, P1, E1, S1, M2, P2, E2, S2, SUM, L, N_NODES };
enum { FIRST_OP = M1, N_OPS = L - M1 + 1 };
// Walk-through steps: 0 = nothing computed yet, 1..N_OPS = forward,
// SEED = set L.grad = 1, then one backward step per operation.
enum { SEED = N_OPS + 1, LAST_STEP = SEED + N_OPS };

typedef enum { K_PARAM, K_DATA, K_CONST, K_OP } Kind;

static const struct { float cx, cy; Kind kind; const char *label, *caption, *why; } LAYOUT[N_NODES] = {
    [X1]   = {  90, 165, K_DATA,  "x1  (data)",  NULL, NULL },
    [Y1]   = { 440,  85, K_DATA,  "y1  (data)",  "right answer 1", NULL },
    [X2]   = {  90, 405, K_DATA,  "x2  (data)",  NULL, NULL },
    [Y2]   = { 440, 485, K_DATA,  "y2  (data)",  "right answer 2", NULL },
    [W]    = {  90, 245, K_PARAM, "w   (knob)",  NULL, NULL },
    [B]    = {  90, 325, K_PARAM, "b   (knob)",  NULL, NULL },
    [HALF] = { 950, 400, K_CONST, "0.5 (const)", NULL, NULL },
    [M1]   = { 270, 165, K_OP, "m1 = w*x1",   NULL,             "Multiply the input x1 by the knob w." },
    [P1]   = { 440, 165, K_OP, "p1 = m1+b",   "prediction 1",   "Add the knob b: this is the model's prediction for point 1." },
    [E1]   = { 610, 165, K_OP, "e1 = p1-y1",  "error 1",        "Compare with the right answer: error = prediction - correct y." },
    [S1]   = { 780, 165, K_OP, "s1 = e1^2",   "squared error 1","Square the error: always positive, and big misses count more." },
    [M2]   = { 270, 405, K_OP, "m2 = w*x2",   NULL,             "Same for point 2: multiply x2 by the knob w." },
    [P2]   = { 440, 405, K_OP, "p2 = m2+b",   "prediction 2",   "Add the knob b: the model's prediction for point 2." },
    [E2]   = { 610, 405, K_OP, "e2 = p2-y2",  "error 2",        "Error for point 2: prediction - correct y." },
    [S2]   = { 780, 405, K_OP, "s2 = e2^2",   "squared error 2","Square it." },
    [SUM]  = { 950, 285, K_OP, "sum = s1+s2", NULL,             "Add up the squared errors." },
    [L]    = {1120, 285, K_OP, "L = sum*0.5", "the LOSS",       "Divide by 2 (the number of points): the average squared error, the LOSS." },
};

static const double INIT[N_NODES] = { [X1] = 1, [Y1] = 3, [X2] = 2, [Y2] = 5, [W] = 1, [B] = 1, [HALF] = 0.5 };

static struct {
    SDL_Window *win;
    SDL_Renderer *ren;
    VizArgs args;
    int frame;
    Graph g;
    int step, selected, train_steps;
    bool training;
    bool touched[N_NODES], touched_before[N_NODES]; // has this node received any grad yet?
    double grad_before[N_NODES];
} app;

// ---------------------------------------------------------------------------
// Build the graph with the engine. This is what using autograd looks like.
// ---------------------------------------------------------------------------
static void build_graph(void) {
    Graph *g = &app.g;
    ag_clear(g);
    int x1 = ag_leaf(g, INIT[X1], "x1"), y1 = ag_leaf(g, INIT[Y1], "y1");
    int x2 = ag_leaf(g, INIT[X2], "x2"), y2 = ag_leaf(g, INIT[Y2], "y2");
    int w = ag_leaf(g, INIT[W], "w"), b = ag_leaf(g, INIT[B], "b");
    int half = ag_leaf(g, INIT[HALF], "0.5");

    int m1 = ag_mul(g, w, x1, "m1");     // point 1
    int p1 = ag_add(g, m1, b, "p1");
    int e1 = ag_sub(g, p1, y1, "e1");
    int s1 = ag_square(g, e1, "s1");
    int m2 = ag_mul(g, w, x2, "m2");     // point 2
    int p2 = ag_add(g, m2, b, "p2");
    int e2 = ag_sub(g, p2, y2, "e2");
    int s2 = ag_square(g, e2, "s2");
    int sum = ag_add(g, s1, s2, "sum");
    int loss = ag_mul(g, sum, half, "L");
    (void)loss;
    SDL_assert(g->count == N_NODES && loss == L);
}

// Bring the graph to walk-through step k: all values, and grads as far as step k.
static void apply_one(int s) {
    Node *n = app.g.n;
    if (s == SEED) { n[L].grad = 1; app.touched[L] = true; return; }
    int i = L - (s - SEED - 1);
    ag_backward_node(&app.g, i);
    if (n[i].a >= 0) app.touched[n[i].a] = true;
    if (n[i].b >= 0) app.touched[n[i].b] = true;
}

static void apply_steps(int k) {
    ag_forward(&app.g);
    for (int i = 0; i < N_NODES; i++) { app.g.n[i].grad = 0; app.touched[i] = false; }
    for (int s = SEED; s <= k; s++) apply_one(s);
}

// Bring to step k, remembering the grads just before it (for explanations).
static void goto_step(int k) {
    apply_steps(k - 1);
    for (int i = 0; i < N_NODES; i++) { app.grad_before[i] = app.g.n[i].grad; app.touched_before[i] = app.touched[i]; }
    if (k >= SEED) apply_one(k);
}

static int current_node(int k, bool *backward) {
    *backward = k > SEED;
    if (k >= 1 && k <= N_OPS) return FIRST_OP + k - 1;
    if (k == SEED) { *backward = true; return L; }
    if (k > SEED) return L - (k - SEED - 1);
    return -1;
}

static bool value_known(int i) { return LAYOUT[i].kind != K_OP || (i - FIRST_OP + 1) <= app.step; }

static void train_step(void) {
    Graph *g = &app.g;
    ag_forward(g);
    ag_backward(g, L);
    g->n[W].val -= LR * g->n[W].grad;   // gradient descent, lesson 00's rule
    g->n[B].val -= LR * g->n[B].grad;
    app.train_steps++;
    app.step = LAST_STEP;
}

static void reset(void) {
    build_graph();
    app.step = 0; app.train_steps = 0; app.training = false; app.selected = W;
}

// ---------------------------------------------------------------------------
// Explanations
// ---------------------------------------------------------------------------
static void describe(char lines[4][200]) {
    Node *n = app.g.n;
    for (int i = 0; i < 4; i++) lines[i][0] = 0;
    bool bw;
    int k = app.step, i = current_node(k, &bw);
    if (k == 0) {
        snprintf(lines[0], 200, "Press RIGHT to run the calculation one step at a time.");
        snprintf(lines[1], 200, "On the left are the inputs: two knobs (w, b) and two data points (x1, y1) and (x2, y2).");
        snprintf(lines[2], 200, "The model is   prediction = w*x + b.   The boxes compute the loss L: how wrong it is on both points.");
        snprintf(lines[3], 200, "Each box is one tiny step. 'val' is its value, 'grad' how much L moves when you nudge it.");
        return;
    }
    if (!bw) { // forward step
        Node *o = &n[i], *a = &n[o->a];
        snprintf(lines[0], 200, "FORWARD step %d/%d: compute %s", k, N_OPS, o->name);
        snprintf(lines[1], 200, "%s", LAYOUT[i].why);
        if (o->op == OP_SQUARE)
            snprintf(lines[2], 200, "%s = %s^2 = (%.2f)^2 = %.2f", o->name, a->name, a->val, o->val);
        else {
            Node *b = &n[o->b];
            char sym = o->op == OP_ADD ? '+' : o->op == OP_SUB ? '-' : '*';
            snprintf(lines[2], 200, "%s = %s %c %s = %.2f %c %.2f = %.2f", o->name, a->name, sym, b->name, a->val, sym, b->val, o->val);
        }
        if (k == N_OPS)
            snprintf(lines[3], 200, "Forward pass done: the loss is L = %.2f. Next, the backward pass: how should each knob move?", n[L].val);
        return;
    }
    if (k == SEED) {
        snprintf(lines[0], 200, "BACKWARD PASS begins at the end: which way should each knob turn to lower L?");
        snprintf(lines[1], 200, "Start with L itself: nudge L by a little and L changes by that same little. So its slope is 1.");
        snprintf(lines[2], 200, "L.grad = 1");
        snprintf(lines[3], 200, "Now each box hands its grad back to its inputs, multiplied by a simple slope rule.");
        return;
    }
    Node *o = &n[i], *a = &n[o->a], *b = o->b >= 0 ? &n[o->b] : NULL;
    snprintf(lines[0], 200, "BACKWARD step %d/%d: %s passes its grad (%.2f) back to its inputs", k - SEED, N_OPS, o->name, o->grad);
    switch (o->op) {
    case OP_MUL:
        snprintf(lines[1], 200, "Multiply: nudge one input by 1 and the output moves by the OTHER input. So: grad x other input.");
        snprintf(lines[2], 200, "%s.grad += %s x %.2f = %.2f x %.2f = %+.2f     %s.grad += %s x %.2f = %.2f x %.2f = %+.2f",
                 a->name, b->name, o->grad, b->val, o->grad, b->val * o->grad,
                 b->name, a->name, o->grad, a->val, o->grad, a->val * o->grad);
        break;
    case OP_ADD:
        snprintf(lines[1], 200, "Add: nudge an input by 1 and the output moves by 1. The grad passes through unchanged.");
        snprintf(lines[2], 200, "%s.grad += 1 x %.2f = %+.2f      %s.grad += 1 x %.2f = %+.2f",
                 a->name, o->grad, o->grad, b->name, o->grad, o->grad);
        break;
    case OP_SUB:
        snprintf(lines[1], 200, "Subtract: like add, but nudging the second input moves the output the other way (-1).");
        snprintf(lines[2], 200, "%s.grad += 1 x %.2f = %+.2f      %s.grad += -1 x %.2f = %+.2f",
                 a->name, o->grad, o->grad, b->name, o->grad, -o->grad);
        break;
    case OP_SQUARE:
        snprintf(lines[1], 200, "Square: the slope of e^2 is 2e (lesson 00: the slope of x^2 is 2x). So: grad x 2 x input.");
        snprintf(lines[2], 200, "%s.grad += 2 x %s x %.2f = 2 x %.2f x %.2f = %+.2f",
                 a->name, a->name, o->grad, a->val, o->grad, 2 * a->val * o->grad);
        break;
    default: break; // this lesson only uses the four ops above
    }
    // Did an input already have a grad from another path?
    int ins[2] = { o->a, o->b };
    for (int j = 0; j < 2; j++) {
        int c = ins[j];
        if (c >= 0 && app.touched_before[c]) {
            snprintf(lines[3], 200, "%s already had grad %.2f from the other point: both paths affect L, so they ADD up: %.2f",
                     n[c].name, app.grad_before[c], n[c].grad);
            break;
        }
    }
    if (!lines[3][0] && k == LAST_STEP)
        snprintf(lines[3], 200, "Done! w.grad = %.2f, b.grad = %.2f. Negative = increasing it lowers L. Press T to take a step.",
                 n[W].grad, n[B].grad);
    if (!lines[3][0])
        snprintf(lines[3], 200, "Chain rule: the grad that arrives is already 'how L moves per nudge of me', so we just multiply.");
}

// ---------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------
static void edge(SDL_Renderer *r, int from, int to, int highlight) {
    float x0 = LAYOUT[from].cx + BOX_W / 2, y0 = LAYOUT[from].cy;
    float x1 = LAYOUT[to].cx - BOX_W / 2, y1 = LAYOUT[to].cy;
    if (highlight == 1) SDL_SetRenderDrawColor(r, 255, 220, 120, 255);      // forward
    else if (highlight == 2) SDL_SetRenderDrawColor(r, 255, 110, 200, 255); // backward
    else SDL_SetRenderDrawColor(r, 85, 85, 105, 255);
    int thick = highlight ? 2 : 1;
    for (int k = 0; k < thick; k++) SDL_RenderLine(r, x0, y0 + k, x1, y1 + k);
    float dx = x1 - x0, dy = y1 - y0, len = sqrtf(dx * dx + dy * dy);
    dx /= len; dy /= len;
    for (float t = -0.45f; t <= 0.45f; t += 0.05f)
        SDL_RenderLine(r, x1, y1, x1 - 9 * (dx - t * dy), y1 - 9 * (dy + t * dx));
}

static void box(SDL_Renderer *r, int i, int highlight) {
    Node *n = &app.g.n[i];
    SDL_FRect rc = { LAYOUT[i].cx - BOX_W / 2, LAYOUT[i].cy - BOX_H / 2, BOX_W, BOX_H };
    SDL_SetRenderDrawColor(r, 28, 28, 38, 255);
    SDL_RenderFillRect(r, &rc);
    switch (LAYOUT[i].kind) {
    case K_PARAM: SDL_SetRenderDrawColor(r, 255, 210, 80, 255); break;
    case K_DATA:  SDL_SetRenderDrawColor(r, 120, 200, 255, 255); break;
    case K_CONST: SDL_SetRenderDrawColor(r, 140, 140, 150, 255); break;
    case K_OP:    SDL_SetRenderDrawColor(r, 200, 200, 215, 255); break;
    }
    SDL_RenderRect(r, &rc);
    viz_text(r, rc.x + 6, rc.y + 6, "%s", LAYOUT[i].label);
    int rings = 0;
    if (highlight == 1) { SDL_SetRenderDrawColor(r, 255, 220, 120, 255); rings = 3; }
    if (highlight == 2) { SDL_SetRenderDrawColor(r, 255, 110, 200, 255); rings = 3; }
    if (i == app.selected && !rings) { SDL_SetRenderDrawColor(r, 80, 230, 230, 255); rings = 2; }
    for (int k = 1; k <= rings; k++) {
        SDL_FRect q = { rc.x - k, rc.y - k, rc.w + 2 * k, rc.h + 2 * k };
        SDL_RenderRect(r, &q);
    }
    SDL_SetRenderDrawColor(r, 235, 235, 240, 255);
    if (value_known(i)) viz_text(r, rc.x + 6, rc.y + 21, "val  %8.3f", n->val);
    else                viz_text(r, rc.x + 6, rc.y + 21, "val         ?");
    SDL_SetRenderDrawColor(r, 255, 110, 200, 255);
    if (app.touched[i]) viz_text(r, rc.x + 6, rc.y + 35, "grad %8.3f", n->grad);
    else { SDL_SetRenderDrawColor(r, 110, 70, 100, 255); viz_text(r, rc.x + 6, rc.y + 35, "grad        ?"); }
    if (LAYOUT[i].caption) {
        SDL_SetRenderDrawColor(r, 140, 140, 155, 255);
        float tw = 8.0f * (float)strlen(LAYOUT[i].caption);
        viz_text(r, LAYOUT[i].cx - tw / 2, rc.y + rc.h + 5, "%s", LAYOUT[i].caption);
    }
}

static int leaf_at(float x, float y) {
    for (int i = 0; i < N_NODES; i++) {
        if (LAYOUT[i].kind == K_OP || LAYOUT[i].kind == K_CONST) continue;
        if (fabsf(x - LAYOUT[i].cx) < BOX_W / 2 && fabsf(y - LAYOUT[i].cy) < BOX_H / 2) return i;
    }
    return -1;
}

static void change_selected(double delta) {
    app.g.n[app.selected].val += delta;
    app.training = false;
}

// ---------------------------------------------------------------------------
// App callbacks
// ---------------------------------------------------------------------------
SDL_AppResult SDL_AppInit(void **appstate, int argc, char **argv) {
    (void)appstate;
    app.args = viz_parse_args(argc, argv);
    if (!SDL_Init(SDL_INIT_VIDEO)) { SDL_Log("SDL_Init: %s", SDL_GetError()); return SDL_APP_FAILURE; }
    if (!SDL_CreateWindowAndRenderer("Lesson 02 - autograd: the computer finds the slopes", WIN_W, WIN_H,
                                     SDL_WINDOW_RESIZABLE, &app.win, &app.ren)) {
        SDL_Log("window: %s", SDL_GetError()); return SDL_APP_FAILURE;
    }
    SDL_SetRenderLogicalPresentation(app.ren, WIN_W, WIN_H, SDL_LOGICAL_PRESENTATION_LETTERBOX);
    SDL_SetRenderVSync(app.ren, 1);
    SDL_SetRenderDrawBlendMode(app.ren, SDL_BLENDMODE_BLEND);
    reset();
    // For screenshots: --step N starts the walk-through at step N.
    for (int i = 1; i + 1 < argc; i++) if (!strcmp(argv[i], "--step")) app.step = atoi(argv[i + 1]);
    return SDL_APP_CONTINUE;
}

SDL_AppResult SDL_AppEvent(void *appstate, SDL_Event *e) {
    (void)appstate;
    SDL_ConvertEventToRenderCoordinates(app.ren, e);
    switch (e->type) {
    case SDL_EVENT_QUIT: return SDL_APP_SUCCESS;
    case SDL_EVENT_KEY_DOWN:
        switch (e->key.key) {
        case SDLK_ESCAPE: return SDL_APP_SUCCESS;
        case SDLK_RIGHT: if (app.step < LAST_STEP) app.step++; app.training = false; break;
        case SDLK_LEFT:  if (app.step > 0) app.step--; app.training = false; break;
        case SDLK_END:   app.step = LAST_STEP; break;
        case SDLK_HOME:  app.step = 0; break;
        case SDLK_UP:    change_selected(+0.5); break;
        case SDLK_DOWN:  change_selected(-0.5); break;
        case SDLK_T:     train_step(); app.training = false; break;
        case SDLK_SPACE: app.training = !app.training; break;
        case SDLK_R:     reset(); break;
        default: break;
        }
        break;
    case SDL_EVENT_MOUSE_BUTTON_DOWN: {
        int i = leaf_at(e->button.x, e->button.y);
        if (i >= 0) app.selected = i;
        break;
    }
    case SDL_EVENT_MOUSE_WHEEL:
        change_selected(e->wheel.y > 0 ? 0.1 : -0.1);
        break;
    default: break;
    }
    return SDL_APP_CONTINUE;
}

SDL_AppResult SDL_AppIterate(void *appstate) {
    (void)appstate;
    SDL_Renderer *ren = app.ren;
    Node *n = app.g.n;
    if (app.training && app.frame % 2 == 0) train_step();

    // "Nudge check" for the selected leaf, like lesson 00's rise/run:
    // change it by a tiny amount and see how much L moves.
    const double eps = 1e-6;
    ag_forward(&app.g);
    double L0 = n[L].val, v0 = n[app.selected].val;
    n[app.selected].val = v0 + eps;
    ag_forward(&app.g);
    double nudge_slope = (n[L].val - L0) / eps;
    n[app.selected].val = v0;

    goto_step(app.step);
    bool bw;
    int cur = current_node(app.step, &bw);

    SDL_SetRenderDrawColor(ren, 18, 18, 24, 255);
    SDL_RenderClear(ren);
    SDL_SetRenderDrawColor(ren, 220, 220, 230, 255);
    viz_text2(ren, 30, 14, "Lesson 02: autograd - the computer finds the slopes");
    SDL_SetRenderDrawColor(ren, 150, 150, 165, 255);
    viz_text(ren, 30, 40, "val = value (forward pass, left to right)     ");
    SDL_SetRenderDrawColor(ren, 255, 110, 200, 255);
    viz_text(ren, 30 + 46 * 8, 40, "grad = how much L moves per nudge of this box (backward pass, right to left)");

    // Edges, then boxes on top.
    for (int i = FIRST_OP; i < N_NODES; i++) {
        int hl = 0;
        if (i == cur && !bw) hl = 1;
        if (i == cur && bw && app.step > SEED) hl = 2;
        edge(ren, n[i].a, i, hl);
        if (n[i].b >= 0) edge(ren, n[i].b, i, hl);
    }
    for (int i = 0; i < N_NODES; i++) {
        int hl = 0;
        if (i == cur) hl = bw ? 2 : 1;
        if (bw && app.step > SEED && cur >= 0 && (i == n[cur].a || i == n[cur].b)) hl = 2;
        box(ren, i, hl);
    }

    // Explanation panel.
    char lines[4][200];
    describe(lines);
    float ex = 30, ey = 548;
    SDL_SetRenderDrawColor(ren, 40, 40, 55, 255);
    SDL_RenderLine(ren, 20, 532, 860, 532);
    SDL_SetRenderDrawColor(ren, bw ? 255 : 255, bw ? 110 : 220, bw ? 200 : 120, 255);
    if (app.step == 0) SDL_SetRenderDrawColor(ren, 220, 220, 230, 255);
    viz_text(ren, ex, ey, "%s", lines[0]);
    SDL_SetRenderDrawColor(ren, 210, 210, 220, 255);
    viz_text(ren, ex, ey + 20, "%s", lines[1]);
    SDL_SetRenderDrawColor(ren, 255, 255, 255, 255);
    viz_text(ren, ex, ey + 38, "%s", lines[2]);
    SDL_SetRenderDrawColor(ren, 150, 150, 165, 255);
    viz_text(ren, ex, ey + 58, "%s", lines[3]);

    // Nudge check.
    float ny = ey + 92;
    SDL_SetRenderDrawColor(ren, 80, 230, 230, 255);
    viz_text(ren, ex, ny, "NUDGE CHECK on %s (click a leaf to change):", n[app.selected].name);
    SDL_SetRenderDrawColor(ren, 210, 210, 220, 255);
    viz_text(ren, ex, ny + 16, "nudge %s by a tiny amount: L moves %.4f times as much (lesson 00's rise/run)", n[app.selected].name, nudge_slope);
    if (app.touched[app.selected]) {
        bool full = app.step == LAST_STEP;
        SDL_SetRenderDrawColor(ren, 255, 110, 200, 255);
        viz_text(ren, ex, ny + 32, "autograd says %s.grad = %.4f %s", n[app.selected].name, n[app.selected].grad,
                 full ? "- same answer, without nudging anything." : "(so far: not all paths are in yet)");
    } else {
        SDL_SetRenderDrawColor(ren, 150, 150, 165, 255);
        viz_text(ren, ex, ny + 32, "autograd: step through the backward pass to compute %s.grad", n[app.selected].name);
    }

    // Training panel.
    Plot tp = { { 900, 560, 340, 130 }, 0, 3, 0, 8 };
    plot_frame(ren, &tp, NULL, "x", NULL);
    SDL_SetRenderDrawColor(ren, 220, 220, 230, 255);
    viz_text(ren, 900, 534, "Training with these grads");
    SDL_SetRenderDrawColor(ren, 150, 150, 165, 255);
    viz_text(ren, 900, 546, "T: one step   SPACE: keep going");
    float w = (float)n[W].val, b = (float)n[B].val;
    SDL_SetRenderDrawColor(ren, 255, 90, 90, 160);
    plot_line(ren, &tp, (float)n[X1].val, (float)n[Y1].val, (float)n[X1].val, w * (float)n[X1].val + b);
    plot_line(ren, &tp, (float)n[X2].val, (float)n[Y2].val, (float)n[X2].val, w * (float)n[X2].val + b);
    SDL_SetRenderDrawColor(ren, 255, 210, 80, 255);
    for (int k = 0; k < 2; k++) { Plot q = tp; q.rect.y += k; plot_line(ren, &q, 0, b, 3, 3 * w + b); }
    SDL_SetRenderDrawColor(ren, 120, 200, 255, 255);
    plot_point(ren, &tp, (float)n[X1].val, (float)n[Y1].val, 7);
    plot_point(ren, &tp, (float)n[X2].val, (float)n[Y2].val, 7);
    SDL_SetRenderDrawColor(ren, 220, 220, 230, 255);
    viz_text(ren, 908, 568, "y = %.3f x + %.3f", w, b);
    viz_text(ren, 908, 582, "loss %.5f", n[L].val);
    SDL_SetRenderDrawColor(ren, 150, 150, 165, 255);
    viz_text(ren, 908, 596, "steps %d   lr %.1f", app.train_steps, LR);

    bool done = viz_maybe_screenshot(ren, &app.args, app.frame++);
    SDL_RenderPresent(ren);
    return done ? SDL_APP_SUCCESS : SDL_APP_CONTINUE;
}

void SDL_AppQuit(void *appstate, SDL_AppResult result) {
    (void)appstate; (void)result;
    ag_free(&app.g);
}
