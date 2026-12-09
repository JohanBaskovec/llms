// Lesson 01 - One neuron, gradient descent.
//
// The smallest possible "neural network": a single neuron with one input
// and no activation function:
//
//                 y_hat = w * x + b
//
// w (the weight) and b (the bias) are the two PARAMETERS. Training means
// finding the w and b that make y_hat close to the real y on our data.
//
// "Close" is measured by the LOSS, here the mean squared error:
//
//                 L(w, b) = 1/N * sum_i (y_hat_i - y_i)^2
//
// Gradient descent: compute the slope of L with respect to each parameter
// (the GRADIENT), then take a small step downhill. Repeat.
//
//                 w <- w - lr * dL/dw
//                 b <- b - lr * dL/db
//
// Every LLM is trained with this exact loop. Only the model (billions of
// parameters instead of 2) and the way we compute the gradient change.
//
// Controls:
//   SPACE        pause / resume
//   click        (on the loss landscape) restart from that (w, b)
//   UP / DOWN    learning rate x2 / /2
//   S            single step (while paused)
//   R            restart from the default starting point
//   N            new random dataset
//   ESC          quit

#include <SDL3/SDL.h>
#define SDL_MAIN_USE_CALLBACKS 1  // SDL runs the loop and calls our SDL_App* functions
#include <SDL3/SDL_main.h>
#include <stdlib.h>
#include "viz.h"

#define WIN_W 1280
#define WIN_H 720
#define N_POINTS 48
#define MAX_HISTORY 20000
#define HEAT_RES 256

// ---------------------------------------------------------------------------
// The data: points scattered around a "true" line that the model must find.
// ---------------------------------------------------------------------------
static const float TRUE_W = 2.0f, TRUE_B = 1.0f, NOISE = 0.6f;

typedef struct { float x[N_POINTS], y[N_POINTS]; } Dataset;

static void make_data(Dataset *d, Rng *rng) {
    for (int i = 0; i < N_POINTS; i++) {
        d->x[i] = rng_uniform(rng, -0.5f, 2.5f);
        d->y[i] = TRUE_W * d->x[i] + TRUE_B + NOISE * rng_normal(rng);
    }
}

// ---------------------------------------------------------------------------
// The model, the loss, the gradient. THIS IS THE PART THAT MATTERS.
// ---------------------------------------------------------------------------
static float predict(float w, float b, float x) {
    return w * x + b;
}

static float loss(const Dataset *d, float w, float b) {
    float sum = 0;
    for (int i = 0; i < N_POINTS; i++) {
        float err = predict(w, b, d->x[i]) - d->y[i];
        sum += err * err;
    }
    return sum / N_POINTS;
}

// Derivatives by hand, with the chain rule. For one point:
//   err      = w*x + b - y
//   L_i      = err^2
//   dL_i/dw  = 2*err * d(err)/dw = 2*err * x
//   dL_i/db  = 2*err * d(err)/db = 2*err * 1
// and the full loss is the average over points, so its gradient is too.
static void gradient(const Dataset *d, float w, float b, float *dw, float *db) {
    float gw = 0, gb = 0;
    for (int i = 0; i < N_POINTS; i++) {
        float err = predict(w, b, d->x[i]) - d->y[i];
        gw += 2 * err * d->x[i];
        gb += 2 * err;
    }
    *dw = gw / N_POINTS;
    *db = gb / N_POINTS;
}

// For a straight line the best w, b can be computed directly ("least
// squares"). Real networks have no such formula, which is why we need
// gradient descent. We only use it to draw a star on the target.
static void best_fit(const Dataset *d, float *w, float *b) {
    float mx = 0, my = 0;
    for (int i = 0; i < N_POINTS; i++) { mx += d->x[i]; my += d->y[i]; }
    mx /= N_POINTS; my /= N_POINTS;
    float cov = 0, var = 0;
    for (int i = 0; i < N_POINTS; i++) {
        cov += (d->x[i] - mx) * (d->y[i] - my);
        var += (d->x[i] - mx) * (d->x[i] - mx);
    }
    *w = cov / var;
    *b = my - *w * mx;
}

// ---------------------------------------------------------------------------
// Training state
// ---------------------------------------------------------------------------
typedef struct {
    float w, b, lr;
    int step;
    bool paused, diverged;
    int n_hist;
    float hist_w[MAX_HISTORY], hist_b[MAX_HISTORY], hist_loss[MAX_HISTORY];
} Trainer;

static void trainer_reset(Trainer *t, const Dataset *d, float w, float b) {
    t->w = w; t->b = b; t->step = 0; t->diverged = false; t->n_hist = 0;
    t->hist_w[0] = w; t->hist_b[0] = b; t->hist_loss[0] = loss(d, w, b);
    t->n_hist = 1;
}

static void train_step(Trainer *t, const Dataset *d) {
    if (t->diverged) return;
    float dw, db;
    gradient(d, t->w, t->b, &dw, &db);
    t->w -= t->lr * dw;
    t->b -= t->lr * db;
    t->step++;

    float L = loss(d, t->w, t->b);
    if (!isfinite(L) || L > 1e12f) { t->diverged = true; t->paused = true; return; }
    if (t->n_hist < MAX_HISTORY) {
        t->hist_w[t->n_hist] = t->w; t->hist_b[t->n_hist] = t->b;
        t->hist_loss[t->n_hist] = L; t->n_hist++;
    }
}

// ---------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------
// The loss landscape: color every (w, b) by its loss. Brighter = lower.
// Thin dark bands are contour lines (lines of equal loss).
static void build_heatmap(SDL_Texture *tex, const Plot *p, const Dataset *d, float min_loss) {
    static uint8_t px[HEAT_RES * HEAT_RES * 4];
    float lo = logf(min_loss), hi = lo;
    static float logl[HEAT_RES * HEAT_RES];
    for (int j = 0; j < HEAT_RES; j++)
        for (int i = 0; i < HEAT_RES; i++) {
            float w = p->xmin + (i + 0.5f) / HEAT_RES * (p->xmax - p->xmin);
            float b = p->ymax - (j + 0.5f) / HEAT_RES * (p->ymax - p->ymin);
            float v = logf(loss(d, w, b));
            logl[j * HEAT_RES + i] = v;
            if (v > hi) hi = v;
        }
    for (int k = 0; k < HEAT_RES * HEAT_RES; k++) {
        float t = (logl[k] - lo) / (hi - lo);
        uint8_t *c = &px[k * 4];
        viridis(1.0f - t, c);
        float band = logl[k] * 3.0f;
        if (band - floorf(band) < 0.08f) { c[0] = c[0] * 6 / 10; c[1] = c[1] * 6 / 10; c[2] = c[2] * 6 / 10; }
        c[3] = 255;
    }
    SDL_UpdateTexture(tex, NULL, px, HEAT_RES * 4);
}

static void draw_star(SDL_Renderer *r, float x, float y, float s) {
    SDL_RenderLine(r, x - s, y, x + s, y);
    SDL_RenderLine(r, x, y - s, x, y + s);
    SDL_RenderLine(r, x - s * 0.7f, y - s * 0.7f, x + s * 0.7f, y + s * 0.7f);
    SDL_RenderLine(r, x - s * 0.7f, y + s * 0.7f, x + s * 0.7f, y - s * 0.7f);
}

// ---------------------------------------------------------------------------
// App: SDL calls SDL_AppInit once, then SDL_AppEvent for each event and
// SDL_AppIterate once per frame, and SDL_AppQuit at the end. This works both
// natively and in the browser (where a never-ending while loop would freeze).
// ---------------------------------------------------------------------------
static const float START_W = -1.0f, START_B = 4.5f;

static struct {
    SDL_Window *win;
    SDL_Renderer *ren;
    SDL_Texture *heat;
    VizArgs args;
    int frame;
    Plot data_plot, land_plot, loss_plot;
    Rng rng;
    Dataset data;
    Trainer tr;
    float best_w, best_b;
} app;

static void new_dataset(void) {
    make_data(&app.data, &app.rng);
    best_fit(&app.data, &app.best_w, &app.best_b);
    build_heatmap(app.heat, &app.land_plot, &app.data, loss(&app.data, app.best_w, app.best_b));
    trainer_reset(&app.tr, &app.data, START_W, START_B);
    app.tr.paused = false;
}

SDL_AppResult SDL_AppInit(void **appstate, int argc, char **argv) {
    (void)appstate;
    app.args = viz_parse_args(argc, argv);
    if (!SDL_Init(SDL_INIT_VIDEO)) { SDL_Log("SDL_Init: %s", SDL_GetError()); return SDL_APP_FAILURE; }
    if (!SDL_CreateWindowAndRenderer("Lesson 01 - one neuron, gradient descent", WIN_W, WIN_H,
                                     SDL_WINDOW_RESIZABLE, &app.win, &app.ren)) {
        SDL_Log("window: %s", SDL_GetError()); return SDL_APP_FAILURE;
    }
    SDL_SetRenderLogicalPresentation(app.ren, WIN_W, WIN_H, SDL_LOGICAL_PRESENTATION_LETTERBOX);
    SDL_SetRenderVSync(app.ren, 1);
    SDL_SetRenderDrawBlendMode(app.ren, SDL_BLENDMODE_BLEND);

    app.data_plot = (Plot){ { 40, 60, 560, 600 }, -1.0f, 3.0f, -2.5f, 8.5f };
    app.land_plot = (Plot){ { 660, 60, 340, 340 }, -2.0f, 6.0f, -4.0f, 6.0f };
    app.loss_plot = (Plot){ { 660, 460, 580, 200 }, 0, 100, -1, 2 };
    app.rng = (Rng){ 0x1234567ULL };
    app.tr.lr = 0.05f;
    app.heat = SDL_CreateTexture(app.ren, SDL_PIXELFORMAT_RGBA32, SDL_TEXTUREACCESS_STREAMING,
                                 HEAT_RES, HEAT_RES);
    new_dataset();
    return SDL_APP_CONTINUE;
}

SDL_AppResult SDL_AppEvent(void *appstate, SDL_Event *e) {
    (void)appstate;
    Trainer *tr = &app.tr;
    SDL_ConvertEventToRenderCoordinates(app.ren, e);
    if (e->type == SDL_EVENT_QUIT) return SDL_APP_SUCCESS;
    if (e->type == SDL_EVENT_KEY_DOWN) {
        switch (e->key.key) {
        case SDLK_ESCAPE: return SDL_APP_SUCCESS;
        case SDLK_SPACE:  if (!tr->diverged) tr->paused = !tr->paused; break;
        case SDLK_UP:     tr->lr *= 2; break;
        case SDLK_DOWN:   tr->lr /= 2; break;
        case SDLK_S:      if (tr->paused) train_step(tr, &app.data); break;
        case SDLK_R:      trainer_reset(tr, &app.data, START_W, START_B); tr->paused = false; break;
        case SDLK_N:      new_dataset(); break;
        default: break;
        }
    }
    if (e->type == SDL_EVENT_MOUSE_BUTTON_DOWN && plot_contains(&app.land_plot, e->button.x, e->button.y)) {
        trainer_reset(tr, &app.data, plot_dx(&app.land_plot, e->button.x), plot_dy(&app.land_plot, e->button.y));
        tr->paused = false;
    }
    return SDL_APP_CONTINUE;
}

SDL_AppResult SDL_AppIterate(void *appstate) {
    (void)appstate;
    SDL_Renderer *ren = app.ren;
    Trainer *tr = &app.tr;
    const Dataset *data = &app.data;
    Plot *data_plot = &app.data_plot, *land_plot = &app.land_plot, *loss_plot = &app.loss_plot;
    float best_w = app.best_w, best_b = app.best_b;

    if (!tr->paused) train_step(tr, data);

    SDL_SetRenderDrawColor(ren, 18, 18, 24, 255);
    SDL_RenderClear(ren);

    // Left: the data and the neuron's current line.
    plot_frame(ren, data_plot, "Data and the neuron's line", "x", "y");
    SDL_SetRenderDrawColor(ren, 255, 90, 90, 110); // residuals: what MSE squares
    for (int i = 0; i < N_POINTS; i++)
        plot_line(ren, data_plot, data->x[i], data->y[i], data->x[i], predict(tr->w, tr->b, data->x[i]));
    SDL_SetRenderDrawColor(ren, 120, 200, 255, 255);
    for (int i = 0; i < N_POINTS; i++) plot_point(ren, data_plot, data->x[i], data->y[i], 6);
    SDL_SetRenderDrawColor(ren, 255, 210, 80, 255);
    for (int k = -1; k <= 1; k++) { // 3px thick line
        Plot p = *data_plot; p.rect.y += k;
        plot_line(ren, &p, p.xmin, predict(tr->w, tr->b, p.xmin), p.xmax, predict(tr->w, tr->b, p.xmax));
    }
    viz_text(ren, data_plot->rect.x + 10, data_plot->rect.y + 20, "y_hat = %.3f * x + %.3f", tr->w, tr->b);
    SDL_SetRenderDrawColor(ren, 255, 90, 90, 255);
    viz_text(ren, data_plot->rect.x + 10, data_plot->rect.y + 34, "red = errors (residuals)");

    // Right top: the loss landscape over (w, b) with the descent path.
    SDL_RenderTexture(ren, app.heat, NULL, &land_plot->rect);
    plot_frame(ren, land_plot, "Loss landscape L(w,b)", "w", "b");
    SDL_SetRenderDrawColor(ren, 255, 255, 255, 255);
    draw_star(ren, plot_sx(land_plot, best_w), plot_sy(land_plot, best_b), 6);
    SDL_SetRenderDrawColor(ren, 255, 80, 80, 255);
    for (int i = 1; i < tr->n_hist; i++)
        plot_line(ren, land_plot, tr->hist_w[i - 1], tr->hist_b[i - 1], tr->hist_w[i], tr->hist_b[i]);
    SDL_SetRenderDrawColor(ren, 255, 255, 255, 255);
    plot_point(ren, land_plot, tr->w, tr->b, 8);
    SDL_SetRenderDrawColor(ren, 150, 150, 165, 255);
    viz_text(ren, land_plot->rect.x, land_plot->rect.y + land_plot->rect.h + 16, "click to start from anywhere");

    // Right side panel: numbers.
    float tx = 1020, ty = 70;
    SDL_SetRenderDrawColor(ren, 220, 220, 230, 255);
    viz_text(ren, tx, ty, "step   %d", tr->step);
    viz_text(ren, tx, ty + 16, "w      %8.4f", tr->w);
    viz_text(ren, tx, ty + 32, "b      %8.4f", tr->b);
    viz_text(ren, tx, ty + 48, "loss   %8.4f", loss(data, tr->w, tr->b));
    viz_text(ren, tx, ty + 64, "lr     %8.4f", tr->lr);
    SDL_SetRenderDrawColor(ren, 150, 150, 165, 255);
    viz_text(ren, tx, ty + 96,  "best w %8.4f", best_w);
    viz_text(ren, tx, ty + 112, "best b %8.4f", best_b);
    viz_text(ren, tx, ty + 128, "min L  %8.4f", loss(data, best_w, best_b));
    viz_text(ren, tx, ty + 170, "SPACE  pause");
    viz_text(ren, tx, ty + 186, "UP/DN  learning rate");
    viz_text(ren, tx, ty + 202, "S      step");
    viz_text(ren, tx, ty + 218, "R      restart");
    viz_text(ren, tx, ty + 234, "N      new data");
    if (tr->diverged) {
        SDL_SetRenderDrawColor(ren, 255, 80, 80, 255);
        viz_text2(ren, tx, ty + 270, "DIVERGED!");
        viz_text(ren, tx, ty + 292, "lr too big: lower it");
        viz_text(ren, tx, ty + 306, "and press R");
    } else if (tr->paused) {
        SDL_SetRenderDrawColor(ren, 255, 210, 80, 255);
        viz_text2(ren, tx, ty + 270, "PAUSED");
    }

    // Right bottom: loss over time (log scale).
    loss_plot->xmax = tr->n_hist < 100 ? 100 : (float)tr->n_hist;
    loss_plot->ymin = log10f(loss(data, best_w, best_b)) - 0.2f;
    float max_loss = tr->hist_loss[0];
    for (int i = 1; i < tr->n_hist; i++) if (tr->hist_loss[i] > max_loss) max_loss = tr->hist_loss[i];
    loss_plot->ymax = log10f(max_loss) + 0.2f;
    if (loss_plot->ymax < loss_plot->ymin + 1) loss_plot->ymax = loss_plot->ymin + 1;
    plot_frame(ren, loss_plot, "Loss vs step (log scale)", "step", NULL);
    SDL_SetRenderDrawColor(ren, 255, 210, 80, 255);
    for (int i = 1; i < tr->n_hist; i++)
        plot_line(ren, loss_plot, (float)(i - 1), log10f(tr->hist_loss[i - 1]), (float)i, log10f(tr->hist_loss[i]));

    bool done = viz_maybe_screenshot(ren, &app.args, app.frame++);
    SDL_RenderPresent(ren);
    return done ? SDL_APP_SUCCESS : SDL_APP_CONTINUE;
}

void SDL_AppQuit(void *appstate, SDL_AppResult result) {
    (void)appstate; (void)result;
    SDL_DestroyTexture(app.heat); // SDL cleans up the window and renderer itself
}
