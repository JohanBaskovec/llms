// Lesson 03 - A neural network (multi-layer perceptron).
//
// The task: points on a plane belong to one of two classes (orange or blue).
// Given a position (x, y), the network must say which class it is. It
// outputs a single number, the SCORE: positive = orange, negative = blue.
//
// A NEURON does what lesson 01's neuron did, plus one twist:
//
//     out = activation( w1*in1 + w2*in2 + ... + b )
//
// a weighted sum of its inputs plus a bias, then an ACTIVATION function that
// bends the result. We use tanh, which squashes any number into -1..1.
//
// A LAYER is a row of neurons that all read the same inputs. A NETWORK
// stacks layers: the outputs of one layer are the inputs of the next.
//
//     (x, y) -> [16 neurons] -> [16 neurons] -> [1 neuron] -> score
//
// Why the activation matters: without it, every neuron is a straight-line
// function, and straight-line functions of straight-line functions are still
// straight lines. One layer or ten, the network could only ever split the
// plane with one straight line. The bend lets layers build curves out of lines.
//
// Training is exactly lessons 00-02: the loss is the average squared error
// between score and target (+1 orange, -1 blue); autograd gives every weight
// its slope; gradient descent nudges every weight downhill. Repeat.
//
// Controls:
//   SPACE        pause / resume training
//   1 2 3 4      dataset: blobs, circle, xor, spiral
//   H            network size (no hidden layer ... 2 layers of 16)
//   A            activation: tanh, relu, none
//   UP / DOWN    learning rate x2 / /2
//   R            restart with new random weights
//   ESC          quit

#include <SDL3/SDL.h>
#define SDL_MAIN_USE_CALLBACKS 1
#include <SDL3/SDL_main.h>
#include "viz.h"
#include "autograd.h"

#define WIN_W 1280
#define WIN_H 720
#define N_POINTS 200
#define MAX_HIDDEN 2
#define MAX_W 16
#define MAX_LAYERS (MAX_HIDDEN + 1)
#define HEAT_RES 128
#define THUMB 24
#define MAX_NEURONS (2 + MAX_HIDDEN * MAX_W + 1)
#define MAX_HIST 2048
#define RANGE 1.2f

// ---------------------------------------------------------------------------
// Datasets
// ---------------------------------------------------------------------------
static const char *DATA_NAMES[] = { "two blobs", "circle", "xor", "spiral" };

typedef struct { float x[N_POINTS], y[N_POINTS], t[N_POINTS]; } Dataset; // t = target, +1 or -1

static void make_data(Dataset *d, int kind, Rng *r) {
    for (int i = 0; i < N_POINTS; i++) {
        float cls = (i % 2) ? 1.0f : -1.0f, x = 0, y = 0;
        switch (kind) {
        case 0: // two blobs: a straight line separates them
            x = cls * 0.45f + 0.25f * rng_normal(r);
            y = cls * 0.35f + 0.25f * rng_normal(r);
            break;
        case 1: { // circle inside a ring
            float a = rng_uniform(r, 0, 6.2831853f);
            float rad = cls > 0 ? rng_uniform(r, 0.0f, 0.45f) : rng_uniform(r, 0.7f, 1.0f);
            x = rad * cosf(a); y = rad * sinf(a);
            break;
        }
        case 2: // xor: opposite corners share a class
            do { x = rng_uniform(r, -1, 1); y = rng_uniform(r, -1, 1); } while (fabsf(x) < 0.08f || fabsf(y) < 0.08f);
            cls = (x * y > 0) ? 1.0f : -1.0f;
            break;
        case 3: { // two interleaved spirals
            float t = rng_uniform(r, 0.0f, 1.0f);
            float a = t * 3.0f * 3.14159265f + (cls > 0 ? 0 : 3.14159265f);
            float rad = 0.08f + 0.92f * t;
            x = rad * cosf(a) + 0.03f * rng_normal(r);
            y = rad * sinf(a) + 0.03f * rng_normal(r);
            break;
        }
        }
        d->x[i] = x; d->y[i] = y; d->t[i] = cls;
    }
}

// ---------------------------------------------------------------------------
// The network
// ---------------------------------------------------------------------------
typedef enum { ACT_TANH, ACT_RELU, ACT_NONE } Act;
static const char *ACT_NAMES[] = { "tanh", "relu", "none (straight lines only)" };

static const struct { const char *name; int n_hidden, width; } ARCHS[] = {
    { "no hidden layer (1 neuron)", 0, 0 },
    { "1 hidden layer of 4",        1, 4 },
    { "1 hidden layer of 16",       1, 16 },
    { "2 hidden layers of 16",      2, 16 },
};
#define N_ARCHS 4

static struct {
    SDL_Window *win;
    SDL_Renderer *ren;
    SDL_Texture *heat, *thumbs;
    VizArgs args;
    int frame;
    Rng rng;
    Dataset data;
    int dataset, arch;
    Act act;
    double lr;
    bool paused;

    // Network shape: sizes[0] = 2 inputs, then hidden layers, then 1 output.
    int n_layers, sizes[MAX_LAYERS + 1];
    int pstart[MAX_LAYERS]; // where each layer's weights start in the graph
    int P;                  // number of parameters (they are graph nodes 0..P-1)
    Graph g;

    int steps;
    double loss, accuracy;
    int n_hist, hist_stride, hist_pending;
    float hist[MAX_HIST];
    int out_node[N_POINTS];
} app;

// Index of the weight from input i to neuron j of layer l. i == in-size is the bias.
static int widx(int l, int j, int i) { return app.pstart[l] + j * (app.sizes[l] + 1) + i; }

static void init_network(void) {
    app.n_layers = ARCHS[app.arch].n_hidden + 1;
    app.sizes[0] = 2;
    for (int l = 1; l < app.n_layers; l++) app.sizes[l] = ARCHS[app.arch].width;
    app.sizes[app.n_layers] = 1;

    // Parameters are the first nodes of the graph. They stay; everything after
    // them is rebuilt at every training step.
    ag_clear(&app.g);
    for (int l = 0; l < app.n_layers; l++) {
        int in = app.sizes[l], out = app.sizes[l + 1];
        app.pstart[l] = app.g.count;
        // Random starting weights, scaled to the number of inputs so that sums
        // start out in a sensible range ("Xavier" initialisation).
        float a = sqrtf(6.0f / (float)(in + out));
        for (int j = 0; j < out; j++) {
            for (int i = 0; i < in; i++) ag_leaf(&app.g, rng_uniform(&app.rng, -a, a), NULL);
            ag_leaf(&app.g, 0.0, NULL); // bias
        }
    }
    app.P = app.g.count;
    app.steps = 0; app.n_hist = 0; app.hist_stride = 1; app.hist_pending = 0;
    app.loss = 0; app.accuracy = 0;
}

static double activate(double v) {
    switch (app.act) {
    case ACT_TANH: return tanh(v);
    case ACT_RELU: return v > 0 ? v : 0;
    default:       return v;
    }
}

// Plain forward pass, no autograd: for drawing. acts[l][j] = output of neuron j in layer l.
static double net_eval(double x, double y, double acts[MAX_LAYERS + 1][MAX_W]) {
    Node *n = app.g.n;
    acts[0][0] = x; acts[0][1] = y;
    for (int l = 0; l < app.n_layers; l++) {
        int in = app.sizes[l];
        for (int j = 0; j < app.sizes[l + 1]; j++) {
            double s = n[widx(l, j, in)].val;
            for (int i = 0; i < in; i++) s += n[widx(l, j, i)].val * acts[l][i];
            acts[l + 1][j] = (l < app.n_layers - 1) ? activate(s) : s;
        }
    }
    return acts[app.n_layers][0];
}

// The same forward pass, built with autograd nodes so we can get the slopes.
static int net_graph(double x, double y) {
    Graph *g = &app.g;
    int in[MAX_W], out[MAX_W];
    in[0] = ag_leaf(g, x, NULL);
    in[1] = ag_leaf(g, y, NULL);
    for (int l = 0; l < app.n_layers; l++) {
        int n_in = app.sizes[l];
        for (int j = 0; j < app.sizes[l + 1]; j++) {
            int s = widx(l, j, n_in); // start from the bias
            for (int i = 0; i < n_in; i++)
                s = ag_add(g, s, ag_mul(g, widx(l, j, i), in[i], NULL), NULL);
            if (l < app.n_layers - 1) {
                if (app.act == ACT_TANH) s = ag_tanh(g, s, NULL);
                else if (app.act == ACT_RELU) s = ag_relu(g, s, NULL);
            }
            out[j] = s;
        }
        memcpy(in, out, sizeof(int) * (size_t)app.sizes[l + 1]);
    }
    return in[0];
}

// One step of training on all the points: build the loss, backprop, nudge.
static void train_step(void) {
    Graph *g = &app.g;
    ag_truncate(g, app.P);
    int total = -1;
    for (int i = 0; i < N_POINTS; i++) {
        int score = net_graph(app.data.x[i], app.data.y[i]);
        app.out_node[i] = score;
        int err = ag_sub(g, score, ag_leaf(g, app.data.t[i], NULL), NULL);
        int sq = ag_square(g, err, NULL);
        total = total < 0 ? sq : ag_add(g, total, sq, NULL);
    }
    int loss = ag_mul(g, total, ag_leaf(g, 1.0 / N_POINTS, NULL), NULL);
    ag_backward(g, loss);

    int correct = 0;
    for (int i = 0; i < N_POINTS; i++)
        if ((g->n[app.out_node[i]].val > 0) == (app.data.t[i] > 0)) correct++;
    app.accuracy = (double)correct / N_POINTS;
    app.loss = g->n[loss].val;

    for (int p = 0; p < app.P; p++) g->n[p].val -= app.lr * g->n[p].grad; // gradient descent
    app.steps++;

    // Loss history, thinned out as it grows so it always fits.
    if (++app.hist_pending >= app.hist_stride) {
        app.hist_pending = 0;
        if (app.n_hist == MAX_HIST) {
            for (int k = 0; k < MAX_HIST / 2; k++) app.hist[k] = app.hist[2 * k];
            app.n_hist = MAX_HIST / 2;
            app.hist_stride *= 2;
        }
        app.hist[app.n_hist++] = (float)app.loss;
    }
}

// ---------------------------------------------------------------------------
// Colors
// ---------------------------------------------------------------------------
static const uint8_t ORANGE[3] = { 255, 150, 50 }, BLUE[3] = { 60, 140, 255 }, DARK[3] = { 26, 26, 34 };

// v in -1..1: blue (negative) ... dark (zero) ... orange (positive).
static void diverge(float v, float strength, uint8_t *c) {
    if (v > 1) v = 1;
    if (v < -1) v = -1;
    const uint8_t *to = v > 0 ? ORANGE : BLUE;
    float t = fabsf(v) * strength;
    for (int k = 0; k < 3; k++) c[k] = (uint8_t)(DARK[k] + (to[k] - DARK[k]) * t);
}

// The decision map: the network's score at every spot of the plane.
static void update_heatmap(void) {
    static uint8_t px[HEAT_RES * HEAT_RES * 4];
    static float sc[HEAT_RES][HEAT_RES];
    double acts[MAX_LAYERS + 1][MAX_W];
    for (int j = 0; j < HEAT_RES; j++)
        for (int i = 0; i < HEAT_RES; i++) {
            double x = -RANGE + 2 * RANGE * (i + 0.5) / HEAT_RES;
            double y = RANGE - 2 * RANGE * (j + 0.5) / HEAT_RES;
            sc[j][i] = (float)tanh(net_eval(x, y, acts));
        }
    for (int j = 0; j < HEAT_RES; j++)
        for (int i = 0; i < HEAT_RES; i++) {
            uint8_t *c = &px[(j * HEAT_RES + i) * 4];
            diverge(sc[j][i], 0.55f, c);
            // The boundary: where the answer flips between orange and blue.
            bool pos = sc[j][i] > 0;
            if ((i + 1 < HEAT_RES && (sc[j][i + 1] > 0) != pos) || (j + 1 < HEAT_RES && (sc[j + 1][i] > 0) != pos))
                c[0] = c[1] = c[2] = 240;
            c[3] = 255;
        }
    SDL_UpdateTexture(app.heat, NULL, px, HEAT_RES * 4);
}

// One small picture per neuron: its output over the whole plane.
static void update_thumbs(void) {
    static uint8_t px[THUMB * MAX_NEURONS * THUMB * 4];
    static float vals[MAX_NEURONS][THUMB * THUMB];
    float maxabs[MAX_NEURONS] = { 0 };
    double acts[MAX_LAYERS + 1][MAX_W];
    for (int j = 0; j < THUMB; j++)
        for (int i = 0; i < THUMB; i++) {
            double x = -RANGE + 2 * RANGE * (i + 0.5) / THUMB, y = RANGE - 2 * RANGE * (j + 0.5) / THUMB;
            net_eval(x, y, acts);
            int k = 0;
            for (int l = 0; l <= app.n_layers; l++)
                for (int u = 0; u < app.sizes[l]; u++, k++) {
                    float v = (float)acts[l][u];
                    vals[k][j * THUMB + i] = v;
                    if (fabsf(v) > maxabs[k]) maxabs[k] = fabsf(v);
                }
        }
    int total = 0;
    for (int l = 0; l <= app.n_layers; l++) total += app.sizes[l];
    for (int k = 0; k < total; k++)
        for (int p = 0; p < THUMB * THUMB; p++) {
            int i = p % THUMB, j = p / THUMB;
            uint8_t *c = &px[(j * THUMB * MAX_NEURONS + k * THUMB + i) * 4];
            diverge(maxabs[k] > 1e-9f ? vals[k][p] / maxabs[k] : 0, 0.9f, c);
            c[3] = 255;
        }
    SDL_UpdateTexture(app.thumbs, NULL, px, THUMB * MAX_NEURONS * 4);
}

// ---------------------------------------------------------------------------
// Network diagram
// ---------------------------------------------------------------------------
static void neuron_pos(int l, int j, float *x, float *y) {
    const float x0 = 690, x1 = 1210, ymid = 285, span = 420;
    *x = x0 + (x1 - x0) * l / app.n_layers;
    int k = app.sizes[l];
    float step = k > 1 ? fminf(30.0f, span / (k - 1)) : 0;
    *y = ymid + (j - (k - 1) / 2.0f) * step;
}

static void draw_network(SDL_Renderer *r) {
    Node *n = app.g.n;
    // Connections: orange = positive weight, blue = negative, brighter = bigger.
    for (int l = 0; l < app.n_layers; l++)
        for (int j = 0; j < app.sizes[l + 1]; j++)
            for (int i = 0; i < app.sizes[l]; i++) {
                float w = (float)n[widx(l, j, i)].val, x0, y0, x1, y1;
                neuron_pos(l, i, &x0, &y0);
                neuron_pos(l + 1, j, &x1, &y1);
                const uint8_t *c = w > 0 ? ORANGE : BLUE;
                float a = fminf(1.0f, fabsf(w) / 2.0f);
                SDL_SetRenderDrawColor(r, c[0], c[1], c[2], (uint8_t)(20 + 200 * a));
                SDL_RenderLine(r, x0, y0, x1, y1);
                if (a > 0.5f) SDL_RenderLine(r, x0, y0 + 1, x1, y1 + 1);
            }
    // Neurons, each showing its own output over the plane.
    int k = 0;
    for (int l = 0; l <= app.n_layers; l++)
        for (int j = 0; j < app.sizes[l]; j++, k++) {
            float x, y;
            neuron_pos(l, j, &x, &y);
            float s = (l == app.n_layers) ? 40 : THUMB;
            SDL_FRect src = { (float)(k * THUMB), 0, THUMB, THUMB };
            SDL_FRect dst = { x - s / 2, y - s / 2, s, s };
            SDL_RenderTexture(r, app.thumbs, &src, &dst);
            SDL_SetRenderDrawColor(r, 200, 200, 215, 255);
            SDL_RenderRect(r, &dst);
        }
    // Labels.
    float x, y;
    SDL_SetRenderDrawColor(r, 150, 150, 165, 255);
    neuron_pos(0, 0, &x, &y); viz_text(r, x - 52, y - 4, "x  ->");
    neuron_pos(0, 1, &x, &y); viz_text(r, x - 52, y - 4, "y  ->");
    neuron_pos(app.n_layers, 0, &x, &y); viz_text(r, x - 20, y + 26, "score");
    for (int l = 1; l < app.n_layers; l++) {
        neuron_pos(l, 0, &x, &y);
        viz_text(r, x - 28, 46, "layer %d", l);
    }
    neuron_pos(0, 0, &x, &y); viz_text(r, x - 24, 46, "inputs");
    neuron_pos(app.n_layers, 0, &x, &y); viz_text(r, x - 24, 46, "output");
}

// ---------------------------------------------------------------------------
// App callbacks
// ---------------------------------------------------------------------------
static void restart(void) {
    make_data(&app.data, app.dataset, &app.rng);
    init_network();
}

SDL_AppResult SDL_AppInit(void **appstate, int argc, char **argv) {
    (void)appstate;
    app.args = viz_parse_args(argc, argv);
    if (!SDL_Init(SDL_INIT_VIDEO)) { SDL_Log("SDL_Init: %s", SDL_GetError()); return SDL_APP_FAILURE; }
    if (!SDL_CreateWindowAndRenderer("Lesson 03 - a neural network", WIN_W, WIN_H,
                                     SDL_WINDOW_RESIZABLE, &app.win, &app.ren)) {
        SDL_Log("window: %s", SDL_GetError()); return SDL_APP_FAILURE;
    }
    SDL_SetRenderLogicalPresentation(app.ren, WIN_W, WIN_H, SDL_LOGICAL_PRESENTATION_LETTERBOX);
    SDL_SetRenderVSync(app.ren, 1);
    SDL_SetRenderDrawBlendMode(app.ren, SDL_BLENDMODE_BLEND);
    app.heat = SDL_CreateTexture(app.ren, SDL_PIXELFORMAT_RGBA32, SDL_TEXTUREACCESS_STREAMING, HEAT_RES, HEAT_RES);
    app.thumbs = SDL_CreateTexture(app.ren, SDL_PIXELFORMAT_RGBA32, SDL_TEXTUREACCESS_STREAMING, THUMB * MAX_NEURONS, THUMB);
    SDL_SetTextureScaleMode(app.heat, SDL_SCALEMODE_LINEAR);

    app.rng = (Rng){ 0xC0FFEEULL };
    app.dataset = 3; app.arch = 3; app.act = ACT_TANH; app.lr = 0.1;
    // For screenshots: --data N --arch N --act N
    for (int i = 1; i + 1 < argc; i++) {
        if (!strcmp(argv[i], "--data")) app.dataset = atoi(argv[i + 1]);
        if (!strcmp(argv[i], "--arch")) app.arch = atoi(argv[i + 1]);
        if (!strcmp(argv[i], "--act"))  app.act = (Act)atoi(argv[i + 1]);
    }
    restart();
    return SDL_APP_CONTINUE;
}

SDL_AppResult SDL_AppEvent(void *appstate, SDL_Event *e) {
    (void)appstate;
    if (e->type == SDL_EVENT_QUIT) return SDL_APP_SUCCESS;
    if (e->type != SDL_EVENT_KEY_DOWN) return SDL_APP_CONTINUE;
    switch (e->key.key) {
    case SDLK_ESCAPE: return SDL_APP_SUCCESS;
    case SDLK_SPACE: app.paused = !app.paused; break;
    case SDLK_1: case SDLK_2: case SDLK_3: case SDLK_4:
        app.dataset = (int)(e->key.key - SDLK_1); restart(); break;
    case SDLK_H: app.arch = (app.arch + 1) % N_ARCHS; init_network(); break;
    case SDLK_A: app.act = (Act)((app.act + 1) % 3); init_network(); break;
    case SDLK_UP: app.lr *= 2; break;
    case SDLK_DOWN: app.lr /= 2; break;
    case SDLK_R: init_network(); break;
    default: break;
    }
    return SDL_APP_CONTINUE;
}

SDL_AppResult SDL_AppIterate(void *appstate) {
    (void)appstate;
    SDL_Renderer *ren = app.ren;

    // Train for a few milliseconds per frame, however many steps that is.
    if (!app.paused) {
        Uint64 t0 = SDL_GetTicksNS();
        do train_step(); while (SDL_GetTicksNS() - t0 < 8000000ULL);
    }
    if (app.frame % 3 == 0) { update_heatmap(); update_thumbs(); }

    SDL_SetRenderDrawColor(ren, 18, 18, 24, 255);
    SDL_RenderClear(ren);

    // Left: data over the decision map.
    Plot dp = { { 30, 64, 580, 580 }, -RANGE, RANGE, -RANGE, RANGE };
    SDL_RenderTexture(ren, app.heat, NULL, &dp.rect);
    plot_frame(ren, &dp, NULL, NULL, NULL);
    SDL_SetRenderDrawColor(ren, 220, 220, 230, 255);
    viz_text2(ren, 30, 14, "Lesson 03: a neural network");
    SDL_SetRenderDrawColor(ren, 150, 150, 165, 255);
    viz_text(ren, 30, 44, "Colours: the network's answer at every spot. White: the boundary.");
    for (int i = 0; i < N_POINTS; i++) {
        SDL_SetRenderDrawColor(ren, 10, 10, 14, 255);
        plot_point(ren, &dp, app.data.x[i], app.data.y[i], 9);
        const uint8_t *c = app.data.t[i] > 0 ? ORANGE : BLUE;
        SDL_SetRenderDrawColor(ren, c[0], c[1], c[2], 255);
        plot_point(ren, &dp, app.data.x[i], app.data.y[i], 6);
    }
    SDL_SetRenderDrawColor(ren, 150, 150, 165, 255);
    viz_text(ren, 30, 668, "SPACE pause   1-4 dataset   H network size   A activation");
    viz_text(ren, 30, 684, "UP/DOWN learning rate   R new random weights");

    // Right: the network itself.
    SDL_SetRenderDrawColor(ren, 220, 220, 230, 255);
    viz_text(ren, 660, 14, "The network. Each square: one neuron's output over the whole plane.");
    SDL_SetRenderDrawColor(ren, 150, 150, 165, 255);
    viz_text(ren, 660, 28, "Lines: weights (orange +, blue -, brighter = bigger).");
    draw_network(ren);

    // Stats.
    float sx = 660, sy = 520;
    SDL_SetRenderDrawColor(ren, 220, 220, 230, 255);
    viz_text(ren, sx, sy,      "data        %d: %s", app.dataset + 1, DATA_NAMES[app.dataset]);
    viz_text(ren, sx, sy + 14, "network     %s", ARCHS[app.arch].name);
    viz_text(ren, sx, sy + 28, "activation  %s", ACT_NAMES[app.act]);
    viz_text(ren, sx, sy + 42, "parameters  %d knobs", app.P);
    viz_text(ren, sx + 330, sy,      "step      %d%s", app.steps, app.paused ? "  (paused)" : "");
    viz_text(ren, sx + 330, sy + 14, "loss      %.4f", app.loss);
    viz_text(ren, sx + 330, sy + 28, "accuracy  %.1f%%", 100 * app.accuracy);
    viz_text(ren, sx + 330, sy + 42, "lr        %.4f", app.lr);

    // Loss curve.
    Plot lp = { { 660, 600, 590, 90 }, 0, 1, -3, 0.3f };
    lp.xmax = (float)(app.n_hist > 1 ? app.n_hist - 1 : 1);
    plot_frame(ren, &lp, NULL, NULL, NULL);
    SDL_SetRenderDrawColor(ren, 150, 150, 165, 255);
    viz_text(ren, 664, 604, "loss (log scale)");
    SDL_SetRenderDrawColor(ren, 255, 210, 80, 255);
    for (int i = 1; i < app.n_hist; i++)
        plot_line(ren, &lp, (float)(i - 1), log10f(app.hist[i - 1] + 1e-6f), (float)i, log10f(app.hist[i] + 1e-6f));

    bool done = viz_maybe_screenshot(ren, &app.args, app.frame++);
    SDL_RenderPresent(ren);
    return done ? SDL_APP_SUCCESS : SDL_APP_CONTINUE;
}

void SDL_AppQuit(void *appstate, SDL_AppResult result) {
    (void)appstate; (void)result;
    SDL_DestroyTexture(app.heat);
    SDL_DestroyTexture(app.thumbs);
    ag_free(&app.g);
}
