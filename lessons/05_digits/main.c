// Lesson 05 - Reading handwritten digits.
//
// Each digit is a 28x28 grey picture: 784 numbers between 0 (white paper)
// and 1 (ink). The network reads all 784 and gives 10 scores, one per digit:
//
//     784 pixels -> [128 neurons, relu] -> [10 neurons] -> 10 scores
//
// New ideas, all in common/tensor.h's tg_softmax_ce:
//   SOFTMAX turns the 10 scores into 10 probabilities that add up to 1.
//   CROSS-ENTROPY is the loss: -log(probability given to the right digit).
//       Sure and right: -log(0.99) = 0.01.  Unsure: -log(0.5) = 0.69.
//       Sure and wrong:  -log(0.01) = 4.6.  It punishes confident mistakes.
//   BATCHES: each step learns from 32 random training digits, not all 60,000.
//   TEST SET: 10,000 digits the network never trains on. Only those tell us
//       if it learned to read, or just memorised its training digits.
//
// Data: run scripts/get_mnist.sh once (downloads the MNIST digits).
//
// Controls:
//   draw         left mouse on the pad; right mouse erases
//   C            clear the pad
//   T            put a random test digit on the pad
//   SPACE        pause / resume training
//   UP / DOWN    learning rate x2 / /2
//   R            restart with new random weights
//   ESC          quit

#include <SDL3/SDL.h>
#define SDL_MAIN_USE_CALLBACKS 1
#include <SDL3/SDL_main.h>
#include "viz.h"
#include "tensor.h"

#define WIN_W 1280
#define WIN_H 720
#define IMG 784
#define HID 128
#define NCLS 10
#define BATCH 32
#define CANVAS 140          // drawing pad resolution (5x the digit's 28)
#define PAD_PX 280          // drawing pad size on screen
#define N_MISTAKES 18
#define MAX_HIST 1024
#define TRAIN_NS 7000000ULL // training time per frame
#define TEST_PER_FRAME 40   // test digits re-checked per frame

// ---------------------------------------------------------------------------
// MNIST files: a small header, then one record after another.
// ---------------------------------------------------------------------------
typedef struct { int n; uint8_t *img; uint8_t *lab; } Digits;

static uint8_t *read_file(const char *path, size_t *size) {
    return (uint8_t *)SDL_LoadFile(path, size);
}

static bool load_digits(Digits *d, const char *dir, const char *prefix) {
    char p1[512], p2[512];
    snprintf(p1, sizeof p1, "%s/%s-images-idx3-ubyte", dir, prefix);
    snprintf(p2, sizeof p2, "%s/%s-labels-idx1-ubyte", dir, prefix);
    size_t s1 = 0, s2 = 0;
    uint8_t *a = read_file(p1, &s1), *b = read_file(p2, &s2);
    if (!a || !b || s1 < 16 || s2 < 8) { SDL_free(a); SDL_free(b); return false; }
    // Read however many complete records the files hold (the web copy is cut short).
    int n1 = (int)((s1 - 16) / IMG), n2 = (int)(s2 - 8);
    d->n = n1 < n2 ? n1 : n2;
    d->img = (uint8_t *)SDL_malloc((size_t)d->n * IMG);
    d->lab = (uint8_t *)SDL_malloc((size_t)d->n);
    memcpy(d->img, a + 16, (size_t)d->n * IMG);
    memcpy(d->lab, b + 8, (size_t)d->n);
    SDL_free(a); SDL_free(b);
    return d->n > 0;
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------
enum { PW1, PB1, PW2, PB2, N_PARAMS };

static struct {
    SDL_Window *win;
    SDL_Renderer *ren;
    SDL_Texture *pad_tex, *seen_tex, *filt_tex, *mist_tex;
    VizArgs args;
    int frame;
    Rng rng;
    Digits train, test;
    bool have_data, paused;
    char data_dir[256];

    TGraph g;           // parameters are tensors 0..3
    float lr;
    long seen;          // training digits seen so far
    double train_acc, loss;
    int test_pos;       // rolling test evaluation
    uint8_t *test_ok, *test_guess, *test_done;
    int n_hist;
    float hist_epoch[MAX_HIST], hist_train[MAX_HIST], hist_test[MAX_HIST];
    double next_hist;

    float canvas[CANVAS * CANVAS];
    float seen_img[IMG];   // the pad, processed the way MNIST digits are
    bool pad_empty;
    float probs[NCLS], logits[NCLS];
    int pad_label;         // known digit if it came from the test set, else -1
    bool drawing, erasing;
    float last_x, last_y;
} app;

// ---------------------------------------------------------------------------
// The network
// ---------------------------------------------------------------------------
static void init_network(void) {
    tg_truncate(&app.g, 0);
    int W1 = tg_leaf(&app.g, IMG, HID), b1 = tg_leaf(&app.g, 1, HID);
    int W2 = tg_leaf(&app.g, HID, NCLS), b2 = tg_leaf(&app.g, 1, NCLS);
    (void)b1; (void)b2;
    float a1 = sqrtf(6.0f / IMG), a2 = sqrtf(6.0f / (HID + NCLS));
    for (int k = 0; k < IMG * HID; k++) app.g.t[W1].val[k] = rng_uniform(&app.rng, -a1, a1);
    for (int k = 0; k < HID * NCLS; k++) app.g.t[W2].val[k] = rng_uniform(&app.rng, -a2, a2);
    app.seen = 0; app.train_acc = 0.1; app.loss = 2.3; app.n_hist = 0; app.next_hist = 0;
    if (app.have_data) {
        memset(app.test_ok, 0, (size_t)app.test.n);
        memset(app.test_done, 0, (size_t)app.test.n);
    }
}

// One training step on a batch of random training digits.
static void train_step(void) {
    TGraph *g = &app.g;
    tg_truncate(g, N_PARAMS);
    int X = tg_leaf(g, BATCH, IMG), Y = tg_leaf(g, BATCH, 1);
    for (int i = 0; i < BATCH; i++) {
        int k = (int)(rng_u32(&app.rng) % (uint32_t)app.train.n);
        for (int p = 0; p < IMG; p++) g->t[X].val[i * IMG + p] = app.train.img[(size_t)k * IMG + p] / 255.0f;
        g->t[Y].val[i] = app.train.lab[k];
    }
    int h = tg_relu(g, tg_add_row(g, tg_matmul(g, X, PW1), PB1));
    int logits = tg_add_row(g, tg_matmul(g, h, PW2), PB2);
    int loss = tg_softmax_ce(g, logits, Y);
    tg_backward(g, loss);
    for (int p = 0; p < N_PARAMS; p++) tg_step(g, p, app.lr);

    int correct = 0;
    for (int i = 0; i < BATCH; i++) {
        const float *row = &g->t[logits].val[i * NCLS];
        int best = 0;
        for (int j = 1; j < NCLS; j++) if (row[j] > row[best]) best = j;
        if (best == (int)g->t[Y].val[i]) correct++;
    }
    app.train_acc = 0.98 * app.train_acc + 0.02 * correct / (double)BATCH; // running average
    app.loss = 0.98 * app.loss + 0.02 * g->t[loss].val[0];
    app.seen += BATCH;
}

// Plain forward pass for one image (for the pad and the test set).
static int predict(const float *x, float *logits, float *probs) {
    const Tensor *W1 = &app.g.t[PW1], *b1 = &app.g.t[PB1], *W2 = &app.g.t[PW2], *b2 = &app.g.t[PB2];
    float h[HID];
    memcpy(h, b1->val, sizeof h);
    for (int p = 0; p < IMG; p++) {
        if (x[p] == 0) continue; // most pixels are blank paper: skip them
        const float *w = &W1->val[p * HID];
        for (int j = 0; j < HID; j++) h[j] += x[p] * w[j];
    }
    for (int j = 0; j < HID; j++) if (h[j] < 0) h[j] = 0;
    for (int c = 0; c < NCLS; c++) {
        float s = b2->val[c];
        for (int j = 0; j < HID; j++) s += h[j] * W2->val[j * NCLS + c];
        logits[c] = s;
    }
    if (probs) tg_softmax_row(logits, probs, NCLS);
    int best = 0;
    for (int c = 1; c < NCLS; c++) if (logits[c] > logits[best]) best = c;
    return best;
}

static double test_accuracy(int *n_checked) {
    int ok = 0, done = 0;
    for (int i = 0; i < app.test.n; i++) if (app.test_done[i]) { done++; ok += app.test_ok[i]; }
    *n_checked = done;
    return done ? (double)ok / done : 0;
}

static void test_some(void) {
    float x[IMG], lg[NCLS];
    for (int k = 0; k < TEST_PER_FRAME; k++) {
        int i = app.test_pos;
        app.test_pos = (app.test_pos + 1) % app.test.n;
        for (int p = 0; p < IMG; p++) x[p] = app.test.img[(size_t)i * IMG + p] / 255.0f;
        int guess = predict(x, lg, NULL);
        app.test_guess[i] = (uint8_t)guess;
        app.test_ok[i] = guess == app.test.lab[i];
        app.test_done[i] = 1;
    }
}

// ---------------------------------------------------------------------------
// The drawing pad. MNIST digits were scaled to fit a 20x20 box and centred by
// their centre of mass in the 28x28 picture. We do the same to your drawing,
// or the network sees something unlike anything it trained on.
// ---------------------------------------------------------------------------
static void brush(float cx, float cy, bool erase) {
    const float R = 6.5f;
    for (int y = (int)(cy - R - 1); y <= (int)(cy + R + 1); y++)
        for (int x = (int)(cx - R - 1); x <= (int)(cx + R + 1); x++) {
            if (x < 0 || y < 0 || x >= CANVAS || y >= CANVAS) continue;
            float d = sqrtf((x - cx) * (x - cx) + (y - cy) * (y - cy));
            float v = d < R - 1.5f ? 1.0f : d < R + 1 ? (R + 1 - d) / 2.5f : 0;
            float *c = &app.canvas[y * CANVAS + x];
            if (erase) *c = fminf(*c, 1 - v);
            else *c = fmaxf(*c, v);
        }
}

static void stroke(float x0, float y0, float x1, float y1, bool erase) {
    float len = sqrtf((x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0));
    int n = (int)(len / 1.5f) + 1;
    for (int i = 0; i <= n; i++) brush(x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n, erase);
}

static void process_pad(void) {
    int x0 = CANVAS, y0 = CANVAS, x1 = -1, y1 = -1;
    for (int y = 0; y < CANVAS; y++)
        for (int x = 0; x < CANVAS; x++)
            if (app.canvas[y * CANVAS + x] > 0.05f) {
                if (x < x0) x0 = x;
                if (x > x1) x1 = x;
                if (y < y0) y0 = y;
                if (y > y1) y1 = y;
            }
    memset(app.seen_img, 0, sizeof app.seen_img);
    app.pad_empty = x1 < 0;
    if (app.pad_empty) return;
    // Scale the drawing's bounding box to fit 20x20 cells, keeping its shape.
    float w = (float)(x1 - x0 + 1), h = (float)(y1 - y0 + 1), side = fmaxf(w, h);
    float s = side / 20.0f;                       // canvas pixels per cell
    float ox = 14 - (w / s) / 2, oy = 14 - (h / s) / 2;
    float tmp[IMG] = { 0 };
    for (int v = 0; v < 28; v++)
        for (int u = 0; u < 28; u++) {
            float sum = 0;                         // average a 4x4 grid of samples in the cell
            for (int a = 0; a < 4; a++)
                for (int b = 0; b < 4; b++) {
                    int cx = (int)(x0 + (u - ox + (b + 0.5f) / 4) * s);
                    int cy = (int)(y0 + (v - oy + (a + 0.5f) / 4) * s);
                    if (cx >= 0 && cy >= 0 && cx < CANVAS && cy < CANVAS) sum += app.canvas[cy * CANVAS + cx];
                }
            tmp[v * 28 + u] = sum / 16;
        }
    // Move it so its centre of mass sits in the middle.
    float m = 0, mx = 0, my = 0;
    for (int p = 0; p < IMG; p++) { m += tmp[p]; mx += tmp[p] * (p % 28); my += tmp[p] * (p / 28); }
    int dx = (int)lroundf(13.5f - mx / m), dy = (int)lroundf(13.5f - my / m);
    for (int v = 0; v < 28; v++)
        for (int u = 0; u < 28; u++) {
            int su = u - dx, sv = v - dy;
            if (su >= 0 && sv >= 0 && su < 28 && sv < 28) app.seen_img[v * 28 + u] = tmp[sv * 28 + su];
        }
}

// Show a test digit on the pad (scaled up onto the canvas).
static void pad_from_test(void) {
    int i = (int)(rng_u32(&app.rng) % (uint32_t)app.test.n);
    for (int y = 0; y < CANVAS; y++)
        for (int x = 0; x < CANVAS; x++)
            app.canvas[y * CANVAS + x] = app.test.img[(size_t)i * IMG + (y / 5) * 28 + x / 5] / 255.0f;
    app.pad_label = app.test.lab[i];
}

// ---------------------------------------------------------------------------
// Textures
// ---------------------------------------------------------------------------
static void grey_to_rgba(const float *v, int n, uint8_t *px) {
    for (int k = 0; k < n; k++) {
        uint8_t c = (uint8_t)(235 - 215 * fminf(1, fmaxf(0, v[k]))); // paper white, ink dark
        px[k * 4] = c; px[k * 4 + 1] = c; px[k * 4 + 2] = (uint8_t)fminf(255, c + 8); px[k * 4 + 3] = 255;
    }
}

static void update_filters(void) {
    // 128 filters (one per hidden neuron), 16 across, 8 down, 28x28 each.
    static uint8_t px[16 * 28 * 8 * 28 * 4];
    const float *W = app.g.t[PW1].val;
    for (int j = 0; j < HID; j++) {
        float mx = 1e-6f;
        for (int p = 0; p < IMG; p++) mx = fmaxf(mx, fabsf(W[p * HID + j]));
        int fx = (j % 16) * 28, fy = (j / 16) * 28;
        for (int p = 0; p < IMG; p++) {
            float v = W[p * HID + j] / mx;
            uint8_t *c = &px[((fy + p / 28) * 16 * 28 + fx + p % 28) * 4];
            // orange: ink here makes the neuron fire more; blue: less
            float t = fabsf(v);
            const float o[3] = { 255, 150, 50 }, b[3] = { 60, 140, 255 }, d[3] = { 26, 26, 34 };
            for (int k = 0; k < 3; k++) c[k] = (uint8_t)(d[k] + ((v > 0 ? o[k] : b[k]) - d[k]) * t);
            c[3] = 255;
        }
    }
    SDL_UpdateTexture(app.filt_tex, NULL, px, 16 * 28 * 4);
}

static int update_mistakes(int *idx) {
    static uint8_t px[N_MISTAKES * 28 * 28 * 4];
    memset(px, 0, sizeof px);
    int n = 0;
    float v[IMG];
    for (int i = 0; i < app.test.n && n < N_MISTAKES; i++) {
        if (!app.test_done[i] || app.test_ok[i]) continue;
        for (int p = 0; p < IMG; p++) v[p] = app.test.img[(size_t)i * IMG + p] / 255.0f;
        uint8_t tmp[IMG * 4];
        grey_to_rgba(v, IMG, tmp);
        for (int r = 0; r < 28; r++) memcpy(&px[(r * N_MISTAKES * 28 + n * 28) * 4], &tmp[r * 28 * 4], 28 * 4);
        idx[n++] = i;
    }
    SDL_UpdateTexture(app.mist_tex, NULL, px, N_MISTAKES * 28 * 4);
    return n;
}

// ---------------------------------------------------------------------------
// App callbacks
// ---------------------------------------------------------------------------
SDL_AppResult SDL_AppInit(void **appstate, int argc, char **argv) {
    (void)appstate;
    app.args = viz_parse_args(argc, argv);
    if (!SDL_Init(SDL_INIT_VIDEO)) { SDL_Log("SDL_Init: %s", SDL_GetError()); return SDL_APP_FAILURE; }
    if (!SDL_CreateWindowAndRenderer("Lesson 05 - handwritten digits", WIN_W, WIN_H, SDL_WINDOW_RESIZABLE, &app.win, &app.ren)) {
        SDL_Log("window: %s", SDL_GetError()); return SDL_APP_FAILURE;
    }
    SDL_SetRenderLogicalPresentation(app.ren, WIN_W, WIN_H, SDL_LOGICAL_PRESENTATION_LETTERBOX);
    SDL_SetRenderVSync(app.ren, 1);
    SDL_SetRenderDrawBlendMode(app.ren, SDL_BLENDMODE_BLEND);
    app.pad_tex = SDL_CreateTexture(app.ren, SDL_PIXELFORMAT_RGBA32, SDL_TEXTUREACCESS_STREAMING, CANVAS, CANVAS);
    app.seen_tex = SDL_CreateTexture(app.ren, SDL_PIXELFORMAT_RGBA32, SDL_TEXTUREACCESS_STREAMING, 28, 28);
    app.filt_tex = SDL_CreateTexture(app.ren, SDL_PIXELFORMAT_RGBA32, SDL_TEXTUREACCESS_STREAMING, 16 * 28, 8 * 28);
    app.mist_tex = SDL_CreateTexture(app.ren, SDL_PIXELFORMAT_RGBA32, SDL_TEXTUREACCESS_STREAMING, N_MISTAKES * 28, 28);
    SDL_SetTextureScaleMode(app.seen_tex, SDL_SCALEMODE_NEAREST);
    SDL_SetTextureScaleMode(app.filt_tex, SDL_SCALEMODE_NEAREST);
    SDL_SetTextureScaleMode(app.mist_tex, SDL_SCALEMODE_NEAREST);

    // Find the data: next to where we run from, or one folder up (when run from build/).
    const char *dirs[] = { "data/mnist", "../data/mnist", "/data/mnist" };
    for (int i = 0; i < 3 && !app.have_data; i++) {
        if (load_digits(&app.train, dirs[i], "train") && load_digits(&app.test, dirs[i], "t10k")) {
            app.have_data = true;
            snprintf(app.data_dir, sizeof app.data_dir, "%s", dirs[i]);
        }
    }
    if (app.have_data) {
        app.test_ok = SDL_calloc((size_t)app.test.n, 1);
        app.test_guess = SDL_calloc((size_t)app.test.n, 1);
        app.test_done = SDL_calloc((size_t)app.test.n, 1);
    } else {
        SDL_Log("MNIST not found: run scripts/get_mnist.sh");
    }
    app.rng = (Rng){ 0x5EED5ULL };
    app.lr = 0.1f;
    app.pad_label = -1;
    init_network();
    if (app.have_data) pad_from_test();
    return SDL_APP_CONTINUE;
}

static bool on_pad(float x, float y) { return x >= 30 && y >= 70 && x < 30 + PAD_PX && y < 70 + PAD_PX; }
static float to_canvas(float s) { return s * CANVAS / PAD_PX; }

SDL_AppResult SDL_AppEvent(void *appstate, SDL_Event *e) {
    (void)appstate;
    SDL_ConvertEventToRenderCoordinates(app.ren, e);
    switch (e->type) {
    case SDL_EVENT_QUIT: return SDL_APP_SUCCESS;
    case SDL_EVENT_KEY_DOWN:
        switch (e->key.key) {
        case SDLK_ESCAPE: return SDL_APP_SUCCESS;
        case SDLK_C: memset(app.canvas, 0, sizeof app.canvas); app.pad_label = -1; break;
        case SDLK_T: if (app.have_data) pad_from_test(); break;
        case SDLK_SPACE: app.paused = !app.paused; break;
        case SDLK_UP: app.lr *= 2; break;
        case SDLK_DOWN: app.lr /= 2; break;
        case SDLK_R: init_network(); break;
        default: break;
        }
        break;
    case SDL_EVENT_MOUSE_BUTTON_DOWN:
        if (on_pad(e->button.x, e->button.y)) {
            if (app.pad_label >= 0) { memset(app.canvas, 0, sizeof app.canvas); app.pad_label = -1; } // start fresh
            app.erasing = e->button.button == SDL_BUTTON_RIGHT;
            app.drawing = !app.erasing;
            app.last_x = to_canvas(e->button.x - 30); app.last_y = to_canvas(e->button.y - 70);
            brush(app.last_x, app.last_y, app.erasing);
        }
        break;
    case SDL_EVENT_MOUSE_MOTION:
        if (app.drawing || app.erasing) {
            float x = to_canvas(e->motion.x - 30), y = to_canvas(e->motion.y - 70);
            stroke(app.last_x, app.last_y, x, y, app.erasing);
            app.last_x = x; app.last_y = y;
        }
        break;
    case SDL_EVENT_MOUSE_BUTTON_UP:
        app.drawing = app.erasing = false;
        break;
    default: break;
    }
    return SDL_APP_CONTINUE;
}

SDL_AppResult SDL_AppIterate(void *appstate) {
    (void)appstate;
    SDL_Renderer *ren = app.ren;
    char buf[256];

    if (app.have_data && !app.paused) {
        Uint64 t0 = SDL_GetTicksNS();
        do train_step(); while (SDL_GetTicksNS() - t0 < TRAIN_NS);
    }
    if (app.have_data) test_some();

    int n_checked = 0;
    double test_acc = app.have_data ? test_accuracy(&n_checked) : 0;
    double epoch = app.have_data ? (double)app.seen / app.train.n : 0;
    if (app.have_data && epoch >= app.next_hist && n_checked >= 200) {
        if (app.n_hist == MAX_HIST) {
            for (int k = 0; k < MAX_HIST / 2; k++) {
                app.hist_epoch[k] = app.hist_epoch[2 * k]; app.hist_train[k] = app.hist_train[2 * k]; app.hist_test[k] = app.hist_test[2 * k];
            }
            app.n_hist = MAX_HIST / 2;
        }
        app.hist_epoch[app.n_hist] = (float)epoch;
        app.hist_train[app.n_hist] = (float)app.train_acc;
        app.hist_test[app.n_hist] = (float)test_acc;
        app.n_hist++;
        app.next_hist = epoch + 0.02;
    }

    // The pad and what the network makes of it.
    process_pad();
    if (!app.pad_empty) predict(app.seen_img, app.logits, app.probs);
    static uint8_t px[CANVAS * CANVAS * 4];
    grey_to_rgba(app.canvas, CANVAS * CANVAS, px);
    SDL_UpdateTexture(app.pad_tex, NULL, px, CANVAS * 4);
    grey_to_rgba(app.seen_img, IMG, px);
    SDL_UpdateTexture(app.seen_tex, NULL, px, 28 * 4);
    static int mistake_idx[N_MISTAKES], n_mistakes = 0;
    if (app.frame % 10 == 0) {
        update_filters();
        if (app.have_data) n_mistakes = update_mistakes(mistake_idx);
    }

    SDL_SetRenderDrawColor(ren, 18, 18, 24, 255);
    SDL_RenderClear(ren);
    SDL_SetRenderDrawColor(ren, 220, 220, 230, 255);
    viz_text2(ren, 30, 14, "Lesson 05: handwritten digits");
    SDL_SetRenderDrawColor(ren, 150, 150, 165, 255);
    viz_text(ren, 30, 44, "Draw a digit (left mouse; right erases, C clears, T: a test digit)");

    SDL_FRect pad = { 30, 70, PAD_PX, PAD_PX };
    SDL_RenderTexture(ren, app.pad_tex, NULL, &pad);
    SDL_SetRenderDrawColor(ren, 90, 90, 110, 255);
    SDL_RenderRect(ren, &pad);
    if (app.pad_label >= 0) {
        SDL_SetRenderDrawColor(ren, 80, 80, 100, 255);
        viz_text(ren, 38, 78, "test digit, labelled %d", app.pad_label);
    }

    SDL_FRect seen = { 330, 84, 84, 84 };
    SDL_SetRenderDrawColor(ren, 150, 150, 165, 255);
    viz_text(ren, 330, 70, "what the network sees");
    SDL_RenderTexture(ren, app.seen_tex, NULL, &seen);
    SDL_SetRenderDrawColor(ren, 90, 90, 110, 255);
    SDL_RenderRect(ren, &seen);
    viz_text(ren, 424, 92, "28 x 28 = 784");
    viz_text(ren, 424, 104, "numbers, scaled");
    viz_text(ren, 424, 116, "and centred like");
    viz_text(ren, 424, 128, "the training digits");

    // Probability bars.
    int best = 0;
    for (int c = 1; c < NCLS; c++) if (app.probs[c] > app.probs[best]) best = c;
    float by = 190;
    for (int c = 0; c < NCLS; c++) {
        float y = by + c * 16, p = app.pad_empty ? 0 : app.probs[c];
        SDL_SetRenderDrawColor(ren, 200, 200, 215, 255);
        viz_text(ren, 330, y + 3, "%d", c);
        SDL_FRect bar = { 346, y, 180 * p, 12 };
        if (c == best && !app.pad_empty) SDL_SetRenderDrawColor(ren, 255, 210, 80, 255);
        else SDL_SetRenderDrawColor(ren, 110, 110, 140, 255);
        SDL_RenderFillRect(ren, &bar);
        SDL_SetRenderDrawColor(ren, 150, 150, 165, 255);
        if (!app.pad_empty) viz_text(ren, 532, y + 3, "%5.1f%%", 100 * p);
    }

    // Explanation of the current answer.
    float ey = 368;
    SDL_SetRenderDrawColor(ren, 255, 255, 255, 255);
    if (app.pad_empty) viz_text(ren, 30, ey, "Draw a digit on the pad.");
    else {
        viz_text2(ren, 30, ey - 4, "Guess: %d  (%.1f%% sure)", best, 100 * app.probs[best]);
        SDL_SetRenderDrawColor(ren, 210, 210, 220, 255);
        int n = snprintf(buf, sizeof buf, "scores:");
        for (int c = 0; c < NCLS; c++) n += snprintf(buf + n, sizeof buf - (size_t)n, " %.1f", app.logits[c]);
        viz_text(ren, 30, ey + 26, "%s", buf);
        viz_text(ren, 30, ey + 40, "softmax: e^score / total of all e^score -> probabilities adding up to 100%%");
        if (app.pad_label >= 0)
            viz_text(ren, 30, ey + 54, "the right answer is %d: cross-entropy loss = -log(%.3f) = %.3f", app.pad_label,
                     app.probs[app.pad_label], -logf(app.probs[app.pad_label] + 1e-12f));
    }
    SDL_SetRenderDrawColor(ren, 150, 150, 165, 255);
    float ty = 450;
    viz_text(ren, 30, ty,       "The network: 784 pixels -> 128 neurons (relu) -> 10 scores, one per digit.");
    viz_text(ren, 30, ty + 14,  "SOFTMAX turns the scores into probabilities. The loss is CROSS-ENTROPY:");
    viz_text(ren, 30, ty + 28,  "-log(probability of the right digit).  sure & right: -log(0.99) = 0.01");
    viz_text(ren, 30, ty + 42,  "                                          unsure:       -log(0.5)  = 0.69");
    viz_text(ren, 30, ty + 56,  "                                          sure & wrong: -log(0.01) = 4.6");
    viz_text(ren, 30, ty + 76,  "Each step learns from a BATCH of 32 random training digits, not all of them:");
    viz_text(ren, 30, ty + 90,  "a slightly noisy direction, but many more steps per second.");
    viz_text(ren, 30, ty + 110, "TEST digits are never trained on: test accuracy tells if it learned to read,");
    viz_text(ren, 30, ty + 124, "not just to remember its training digits.");
    viz_text(ren, 30, ty + 150, "SPACE pause   UP/DOWN learning rate   R restart");
    if (!app.have_data) {
        SDL_SetRenderDrawColor(ren, 255, 90, 90, 255);
        viz_text2(ren, 30, 640, "No digits found!");
        viz_text(ren, 30, 664, "Run scripts/get_mnist.sh once, then start again from the repository folder.");
    }

    // Right side: learned filters.
    SDL_SetRenderDrawColor(ren, 220, 220, 230, 255);
    viz_text(ren, 660, 14, "What each of the 128 neurons looks for (its 784 weights, as a picture)");
    SDL_SetRenderDrawColor(ren, 150, 150, 165, 255);
    viz_text(ren, 660, 28, "orange: ink here makes it fire more. blue: ink here makes it fire less.");
    for (int j = 0; j < HID; j++) {
        SDL_FRect src = { (float)((j % 16) * 28), (float)((j / 16) * 28), 28, 28 };
        SDL_FRect dst = { 660 + (j % 16) * 37.0f, 46 + (j / 16) * 33.0f, 31, 31 };
        SDL_RenderTexture(ren, app.filt_tex, &src, &dst);
    }

    // Stats and accuracy chart.
    float sy = 318;
    SDL_SetRenderDrawColor(ren, 220, 220, 230, 255);
    viz_text(ren, 660, sy, "digits seen  %ld  (epoch %.2f)", app.seen, epoch);
    viz_text(ren, 660, sy + 14, "train digits %d   test digits %d", app.train.n, app.test.n);
    viz_text(ren, 990, sy, "learning rate %.3f%s", app.lr, app.paused ? "  (paused)" : "");
    viz_text(ren, 990, sy + 14, "loss          %.3f", app.loss);
    SDL_SetRenderDrawColor(ren, 120, 200, 255, 255);
    viz_text(ren, 660, sy + 32, "train accuracy %.1f%%  (recent batches)", 100 * app.train_acc);
    SDL_SetRenderDrawColor(ren, 255, 210, 80, 255);
    viz_text(ren, 990, sy + 32, "test accuracy %.2f%%", 100 * test_acc);

    float xmax = app.n_hist > 0 ? fmaxf(0.5f, app.hist_epoch[app.n_hist - 1]) : 0.5f;
    Plot ap = { { 660, 372, 590, 150 }, 0, xmax, 0.5f, 1.0f };
    plot_frame(ren, &ap, NULL, "epochs", NULL);
    SDL_SetRenderDrawColor(ren, 70, 70, 85, 255);
    for (int k = 6; k <= 9; k++) plot_line(ren, &ap, 0, k / 10.0f, xmax, k / 10.0f);
    SDL_SetRenderDrawColor(ren, 150, 150, 165, 255);
    viz_text(ren, 664, 376, "accuracy 50%% - 100%%");
    viz_text(ren, 1214, plot_sy(&ap, 0.9f) - 4, "90%%");
    for (int k = 1; k < app.n_hist; k++) {
        SDL_SetRenderDrawColor(ren, 120, 200, 255, 255);
        plot_line(ren, &ap, app.hist_epoch[k - 1], app.hist_train[k - 1], app.hist_epoch[k], app.hist_train[k]);
        SDL_SetRenderDrawColor(ren, 255, 210, 80, 255);
        plot_line(ren, &ap, app.hist_epoch[k - 1], app.hist_test[k - 1], app.hist_epoch[k], app.hist_test[k]);
    }

    // Mistakes.
    SDL_SetRenderDrawColor(ren, 220, 220, 230, 255);
    viz_text(ren, 660, 552, "Test digits it currently gets wrong  (right answer -> its guess)");
    for (int k = 0; k < n_mistakes; k++) {
        SDL_FRect src = { (float)(k * 28), 0, 28, 28 };
        SDL_FRect dst = { 660 + (k % 9) * 65.0f, 570 + (k / 9) * 70.0f, 42, 42 };
        SDL_RenderTexture(ren, app.mist_tex, &src, &dst);
        int i = mistake_idx[k];
        SDL_SetRenderDrawColor(ren, 200, 200, 215, 255);
        viz_text(ren, dst.x + 2, dst.y + 46, "%d->%d", app.test.lab[i], app.test_guess[i]);
    }

    bool done = viz_maybe_screenshot(ren, &app.args, app.frame++);
    SDL_RenderPresent(ren);
    return done ? SDL_APP_SUCCESS : SDL_APP_CONTINUE;
}

void SDL_AppQuit(void *appstate, SDL_AppResult result) {
    (void)appstate; (void)result;
    tg_free(&app.g);
}
