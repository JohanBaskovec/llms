// Lesson 00 - Slopes, and how to walk downhill.
//
// Everything in machine learning rests on one idea: if you know which way
// is downhill, you can find the bottom by taking small steps.
//
// 1. A FUNCTION takes a number and gives back a number: f(x) = x^2.
//    Plot it and you get a curve, a landscape of hills and valleys.
//
// 2. The SLOPE at a point says how steep the curve is there:
//         slope > 0   the curve goes UP as x grows (uphill to the right)
//         slope < 0   the curve goes DOWN as x grows (downhill to the right)
//         slope = 0   flat: the bottom of a valley (or a hilltop)
//
// 3. To measure the slope, take a tiny step h and compare heights:
//         slope ~= rise / run = (f(x + h) - f(x)) / h
//    The smaller h, the better the estimate. The exact value you get as h
//    shrinks to zero is called the DERIVATIVE, written f'(x).
//    (For f(x) = x^2 it works out to f'(x) = 2x.)
//
// 4. GRADIENT DESCENT: to find the bottom, step against the slope:
//         x <- x - lr * f'(x)
//    If the slope is positive, x decreases (we go left, downhill).
//    If negative, x increases. Steep slope = big step, flat = small step.
//    lr, the LEARNING RATE, scales how big the steps are.
//
// That's it. In lesson 01, x becomes two knobs (w and b), the curve becomes
// a surface, f becomes "how wrong the model is", and the same rule finds
// the best model. An LLM has billions of knobs; the rule doesn't change.
//
// Controls:
//   drag         move the ball (on either plot)
//   SPACE        let the ball roll downhill (gradient descent), or stop it
//   UP / DOWN    learning rate x2 / /2
//   LEFT / RIGHT the "run" h of the rise/run triangle /2 / x2
//   1 / 2 / 3    choose the curve
//   ESC          quit

#include <SDL3/SDL.h>
#define SDL_MAIN_USE_CALLBACKS 1
#include <SDL3/SDL_main.h>
#include "viz.h"

#define WIN_W 1280
#define WIN_H 720
#define MAX_TRAIL 512
#define STEP_FRAMES 15 // frames between descent steps, so you can follow them

// ---------------------------------------------------------------------------
// The curves, each with its derivative worked out by hand.
// ---------------------------------------------------------------------------
static float f_bowl(float x)    { return x * x; }
static float df_bowl(float x)   { return 2 * x; }

static float f_trap(float x)    { return 0.25f * x * x * x * x - x * x + 0.3f * x + 1; }
static float df_trap(float x)   { return x * x * x - 2 * x + 0.3f; }

static float f_wiggle(float x)  { return 0.15f * x * x + 0.6f * sinf(3 * x); }
static float df_wiggle(float x) { return 0.3f * x + 1.8f * cosf(3 * x); }

typedef struct {
    const char *name, *formula, *dformula, *note1, *note2;
    float (*f)(float);
    float (*df)(float);
    float xmin, xmax, ymin, ymax, dmin, dmax, start_x, lr;
} Curve;

static const Curve CURVES[] = {
    { "a bowl", "f(x)  = x^2", "f'(x) = 2x",
      "One valley. Every start rolls to x = 0.", "Try lr 0.8 (zig-zag) and 1.6 (explodes).",
      f_bowl, df_bowl, -3, 3, -1, 9.5f, -6.5f, 6.5f, 2.0f, 0.1f },
    { "a trap", "f(x)  = x^4/4 - x^2 + 0.3x + 1", "f'(x) = x^3 - 2x + 0.3",
      "Two valleys. The right one is not the lowest:", "a LOCAL minimum. Start on the left side.",
      f_trap, df_trap, -2.5f, 2.5f, -1, 6, -11, 11, 2.2f, 0.05f },
    { "a wiggle", "f(x)  = 0.15x^2 + 0.6 sin(3x)", "f'(x) = 0.3x + 1.8 cos(3x)",
      "Many little valleys. Where the ball ends up", "depends on where it starts, and on lr.",
      f_wiggle, df_wiggle, -4, 4, -1, 3.3f, -3, 3, 3.6f, 0.05f },
};

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------
static struct {
    SDL_Window *win;
    SDL_Renderer *ren;
    VizArgs args;
    int frame;
    Plot fplot, dplot;
    const Curve *c;
    float x, prev_x;  // ball position; prev_x is where it was before the last step (for animation)
    float h, lr;
    bool rolling, dragging, flew_off;
    int steps, frames_since_step;
    int n_trail;
    float trail[MAX_TRAIL];
} app;

static void set_curve(int i) {
    app.c = &CURVES[i];
    app.fplot = (Plot){ { 40, 60, 820, 380 }, app.c->xmin, app.c->xmax, app.c->ymin, app.c->ymax };
    app.dplot = (Plot){ { 40, 500, 820, 180 }, app.c->xmin, app.c->xmax, app.c->dmin, app.c->dmax };
    app.lr = app.c->lr;
}

static void place_ball(float x) {
    if (x < app.c->xmin) x = app.c->xmin;
    if (x > app.c->xmax) x = app.c->xmax;
    app.x = app.prev_x = x;
    app.steps = 0; app.n_trail = 0; app.flew_off = false;
    app.frames_since_step = STEP_FRAMES;
}

// One step of gradient descent. This line is the whole algorithm.
static void descent_step(void) {
    app.prev_x = app.x;
    app.x = app.x - app.lr * app.c->df(app.x);
    app.steps++;
    app.frames_since_step = 0;
    if (app.n_trail < MAX_TRAIL) app.trail[app.n_trail++] = app.prev_x;
    float range = app.c->xmax - app.c->xmin;
    if (!isfinite(app.x) || app.x < app.c->xmin - 3 * range || app.x > app.c->xmax + 3 * range) { app.flew_off = true; app.rolling = false; }
}

// ---------------------------------------------------------------------------
// App callbacks
// ---------------------------------------------------------------------------
SDL_AppResult SDL_AppInit(void **appstate, int argc, char **argv) {
    (void)appstate;
    app.args = viz_parse_args(argc, argv);
    if (!SDL_Init(SDL_INIT_VIDEO)) { SDL_Log("SDL_Init: %s", SDL_GetError()); return SDL_APP_FAILURE; }
    if (!SDL_CreateWindowAndRenderer("Lesson 00 - slopes, and walking downhill", WIN_W, WIN_H,
                                     SDL_WINDOW_RESIZABLE, &app.win, &app.ren)) {
        SDL_Log("window: %s", SDL_GetError()); return SDL_APP_FAILURE;
    }
    SDL_SetRenderLogicalPresentation(app.ren, WIN_W, WIN_H, SDL_LOGICAL_PRESENTATION_LETTERBOX);
    SDL_SetRenderVSync(app.ren, 1);
    SDL_SetRenderDrawBlendMode(app.ren, SDL_BLENDMODE_BLEND);
    app.h = 0.5f;
    set_curve(0);
    place_ball(app.c->start_x);
    return SDL_APP_CONTINUE;
}

static void drag_to(float sx, float sy) {
    const Plot *p = plot_contains(&app.fplot, sx, sy) || sy < app.dplot.rect.y - 30 ? &app.fplot : &app.dplot;
    place_ball(plot_dx(p, sx));
    app.rolling = false;
}

SDL_AppResult SDL_AppEvent(void *appstate, SDL_Event *e) {
    (void)appstate;
    SDL_ConvertEventToRenderCoordinates(app.ren, e);
    switch (e->type) {
    case SDL_EVENT_QUIT: return SDL_APP_SUCCESS;
    case SDL_EVENT_KEY_DOWN:
        switch (e->key.key) {
        case SDLK_ESCAPE: return SDL_APP_SUCCESS;
        case SDLK_SPACE:
            if (app.flew_off) place_ball(app.c->start_x);
            app.rolling = !app.rolling;
            break;
        case SDLK_UP:    app.lr *= 2; break;
        case SDLK_DOWN:  app.lr /= 2; break;
        case SDLK_LEFT:  if (app.h > 0.002f) app.h /= 2; break;
        case SDLK_RIGHT: if (app.h < 2) app.h *= 2; break;
        case SDLK_1: case SDLK_2: case SDLK_3:
            set_curve((int)(e->key.key - SDLK_1));
            place_ball(app.c->start_x);
            app.rolling = false;
            break;
        default: break;
        }
        break;
    case SDL_EVENT_MOUSE_BUTTON_DOWN:
        if (plot_contains(&app.fplot, e->button.x, e->button.y) ||
            plot_contains(&app.dplot, e->button.x, e->button.y)) {
            app.dragging = true;
            drag_to(e->button.x, e->button.y);
        }
        break;
    case SDL_EVENT_MOUSE_MOTION:
        if (app.dragging) drag_to(e->motion.x, e->motion.y);
        break;
    case SDL_EVENT_MOUSE_BUTTON_UP:
        app.dragging = false;
        break;
    default: break;
    }
    return SDL_APP_CONTINUE;
}

// Draw a function as a thick polyline.
static void draw_curve(SDL_Renderer *r, const Plot *p, float (*fn)(float)) {
    const int N = 400;
    for (int k = 0; k <= 1; k++) {
        Plot q = *p; q.rect.y += k;
        float px = p->xmin, py = fn(px);
        for (int i = 1; i <= N; i++) {
            float x = p->xmin + (p->xmax - p->xmin) * i / N, y = fn(x);
            plot_line(r, &q, px, py, x, y);
            px = x; py = y;
        }
    }
}

SDL_AppResult SDL_AppIterate(void *appstate) {
    (void)appstate;
    SDL_Renderer *ren = app.ren;
    const Curve *c = app.c;
    const Plot *fp = &app.fplot, *dp = &app.dplot;

    // Advance the simulation: one descent step every STEP_FRAMES frames.
    app.frames_since_step++;
    if (app.rolling && app.frames_since_step >= STEP_FRAMES) descent_step();

    // Where to draw the ball: glide from prev_x to x for a smooth animation.
    float t = app.frames_since_step / (float)(STEP_FRAMES * 0.6f);
    if (t > 1) t = 1;
    t = t * t * (3 - 2 * t);
    float bx = app.prev_x + (app.x - app.prev_x) * t;

    // The numbers we explain on screen, all at the ball's (target) position.
    float x = app.x, fx = c->f(x), slope = c->df(x);
    float fxh = c->f(x + app.h), rise = fxh - fx, est = rise / app.h;
    float step = -app.lr * slope;

    SDL_SetRenderDrawColor(ren, 18, 18, 24, 255);
    SDL_RenderClear(ren);

    // ---- Top: the curve, the ball, the tangent, the rise/run triangle ----
    plot_frame(ren, fp, "The curve f(x): a landscape to roll down", "x", "f(x)");
    SDL_SetRenderDrawColor(ren, 120, 200, 255, 255);
    draw_curve(ren, fp, c->f);

    // Everything below is clipped to the plot so nothing spills out.
    SDL_Rect clip = { (int)fp->rect.x, (int)fp->rect.y, (int)fp->rect.w, (int)fp->rect.h };
    SDL_SetRenderClipRect(ren, &clip);

    // Trail of previous steps: dots joined by lines.
    for (int i = 0; i < app.n_trail; i++) {
        float a = app.trail[i], b = (i + 1 < app.n_trail) ? app.trail[i + 1] : app.x;
        SDL_SetRenderDrawColor(ren, 255, 120, 80, 140);
        plot_line(ren, fp, a, c->f(a), b, c->f(b));
        SDL_SetRenderDrawColor(ren, 255, 120, 80, 255);
        plot_point(ren, fp, a, c->f(a), 5);
    }

    if (!app.flew_off && !app.rolling) {
        // Rise/run triangle: from (x, f(x)) go right by h, then up by "rise".
        float ax = plot_sx(fp, x), ay = plot_sy(fp, fx);
        float cx = plot_sx(fp, x + app.h), cy = plot_sy(fp, fxh);
        SDL_SetRenderDrawColor(ren, 170, 170, 190, 160); // the secant line through both points
        plot_line(ren, fp, x - 1.5f * app.h - 0.5f, fx + est * (-1.5f * app.h - 0.5f),
                  x + 2.5f * app.h + 0.5f, fx + est * (2.5f * app.h + 0.5f));
        SDL_SetRenderDrawColor(ren, 80, 220, 160, 255); // run
        SDL_RenderLine(ren, ax, ay, cx, ay);
        SDL_RenderLine(ren, ax, ay + 1, cx, ay + 1);
        viz_text(ren, (ax + cx) / 2 - 8, ay + (rise >= 0 ? 6 : -14), "run");
        SDL_SetRenderDrawColor(ren, 230, 110, 230, 255); // rise
        SDL_RenderLine(ren, cx, ay, cx, cy);
        SDL_RenderLine(ren, cx + 1, ay, cx + 1, cy);
        viz_text(ren, cx + 6, (ay + cy) / 2 - 4, "rise");
        SDL_SetRenderDrawColor(ren, 230, 110, 230, 255);
        SDL_FRect q = { cx - 3, cy - 3, 6, 6 };
        SDL_RenderFillRect(ren, &q);
    }

    if (!app.flew_off) {
        // Tangent line: the straight line with exactly the slope at the ball.
        // Drawn with a fixed length on screen, however steep it is.
        float bfx = c->f(bx), bslope = c->df(bx);
        float ux = fp->rect.w / (fp->xmax - fp->xmin);              // pixels per x unit
        float uy = -bslope * fp->rect.h / (fp->ymax - fp->ymin);    // pixels per x unit, vertically
        float len = sqrtf(ux * ux + uy * uy), half = 130;
        float tx0 = plot_sx(fp, bx), ty0 = plot_sy(fp, bfx);
        SDL_SetRenderDrawColor(ren, 255, 210, 80, 255);
        for (int k = -1; k <= 1; k++)
            SDL_RenderLine(ren, tx0 - ux / len * half, ty0 - uy / len * half + k,
                           tx0 + ux / len * half, ty0 + uy / len * half + k);
        // The ball.
        SDL_SetRenderDrawColor(ren, 255, 255, 255, 255);
        float sx = plot_sx(fp, bx), sy = plot_sy(fp, bfx);
        if (plot_contains(fp, sx, sy)) viz_fill_circle(ren, sx, sy - 7, 7);
        // Arrow: where the next gradient descent step would take us.
        if (fabsf(step) > 1e-4f) {
            float ex = plot_sx(fp, x + step);
            SDL_SetRenderDrawColor(ren, 255, 120, 80, 255);
            float yy = fp->rect.y + fp->rect.h - 14;
            viz_arrow(ren, plot_sx(fp, x), yy, ex, yy, 10);
            viz_text(ren, plot_sx(fp, x) - 32, yy - 16, "next step");
            SDL_SetRenderDrawColor(ren, 255, 120, 80, 70);
            SDL_RenderLine(ren, plot_sx(fp, x), sy, plot_sx(fp, x), yy);
        }
    }
    SDL_SetRenderClipRect(ren, NULL);
    if (app.flew_off) {
        SDL_SetRenderDrawColor(ren, 255, 80, 80, 255);
        viz_text2(ren, fp->rect.x + 260, fp->rect.y + 160, "The ball flew off!");
        viz_text(ren, fp->rect.x + 260, fp->rect.y + 190, "lr is too big: each step overshoots further.");
        viz_text(ren, fp->rect.x + 260, fp->rect.y + 204, "Press DOWN a few times, then SPACE to retry.");
    }
    SDL_SetRenderDrawColor(ren, 150, 150, 165, 255);
    viz_text(ren, fp->rect.x + 10, fp->rect.y + 20, "%s", c->note1);
    viz_text(ren, fp->rect.x + 10, fp->rect.y + 34, "%s", c->note2);

    // ---- Bottom: the slope at every x ----
    SDL_FRect up = { dp->rect.x, dp->rect.y, dp->rect.w, plot_sy(dp, 0) - dp->rect.y };
    SDL_FRect dn = { dp->rect.x, plot_sy(dp, 0), dp->rect.w, dp->rect.y + dp->rect.h - plot_sy(dp, 0) };
    SDL_SetRenderDrawColor(ren, 255, 120, 80, 22);
    SDL_RenderFillRect(ren, &up);
    SDL_SetRenderDrawColor(ren, 80, 160, 255, 22);
    SDL_RenderFillRect(ren, &dn);
    plot_frame(ren, dp, "The slope f'(x) at every x", "x", NULL);
    SDL_SetRenderDrawColor(ren, 255, 140, 110, 255);
    viz_text(ren, dp->rect.x + 10, dp->rect.y + 8, "slope > 0: uphill to the right, so step LEFT");
    SDL_SetRenderDrawColor(ren, 110, 170, 255, 255);
    viz_text(ren, dp->rect.x + 10, dp->rect.y + dp->rect.h - 16, "slope < 0: downhill to the right, so step RIGHT");
    SDL_SetRenderDrawColor(ren, 200, 200, 210, 255);
    viz_text(ren, dp->rect.x + dp->rect.w - 340, plot_sy(dp, 0) - 12, "slope = 0: flat (valley floor or hilltop)");
    SDL_SetRenderDrawColor(ren, 160, 160, 180, 255);
    SDL_RenderLine(ren, dp->rect.x, plot_sy(dp, 0), dp->rect.x + dp->rect.w, plot_sy(dp, 0));
    SDL_SetRenderDrawColor(ren, 255, 210, 80, 255);
    draw_curve(ren, dp, c->df);
    if (!app.flew_off) {
        SDL_SetRenderDrawColor(ren, 255, 255, 255, 90);
        plot_line(ren, dp, bx, dp->ymin, bx, dp->ymax);
        SDL_SetRenderDrawColor(ren, 255, 255, 255, 255);
        float sx = plot_sx(dp, bx), sy = plot_sy(dp, c->df(bx));
        if (plot_contains(dp, sx, sy)) viz_fill_circle(ren, sx, sy, 5);
    }

    // ---- Side panel: the arithmetic, live ----
    float tx = 900, ty = 64;
    SDL_SetRenderDrawColor(ren, 220, 220, 230, 255);
    viz_text2(ren, tx, ty, "Curve %d: %s", (int)(c - CURVES) + 1, c->name);
    viz_text(ren, tx, ty + 30, "%s", c->formula);
    viz_text(ren, tx, ty + 44, "%s", c->dformula);

    ty += 76;
    SDL_SetRenderDrawColor(ren, 255, 255, 255, 255);
    viz_text(ren, tx, ty, "AT THE BALL");
    SDL_SetRenderDrawColor(ren, 220, 220, 230, 255);
    viz_text(ren, tx, ty + 16, "x            %11.4f", x);
    viz_text(ren, tx, ty + 30, "height f(x)  %11.4f", fx);
    SDL_SetRenderDrawColor(ren, 255, 210, 80, 255);
    viz_text(ren, tx, ty + 44, "slope f'(x)  %11.4f  (yellow line)", slope);

    ty += 76;
    SDL_SetRenderDrawColor(ren, 255, 255, 255, 255);
    viz_text(ren, tx, ty, "MEASURING THE SLOPE");
    SDL_SetRenderDrawColor(ren, 80, 220, 160, 255);
    viz_text(ren, tx, ty + 16, "run  = h               %9.4f", app.h);
    SDL_SetRenderDrawColor(ren, 230, 110, 230, 255);
    viz_text(ren, tx, ty + 30, "rise = f(x+h) - f(x)   %9.4f", rise);
    SDL_SetRenderDrawColor(ren, 220, 220, 230, 255);
    viz_text(ren, tx, ty + 44, "rise / run             %9.4f", est);
    viz_text(ren, tx, ty + 58, "exact slope f'(x)      %9.4f", slope);
    SDL_SetRenderDrawColor(ren, 150, 150, 165, 255);
    viz_text(ren, tx, ty + 76, "LEFT shrinks h: rise/run gets closer");
    viz_text(ren, tx, ty + 90, "to the exact slope (the derivative).");

    ty += 124;
    SDL_SetRenderDrawColor(ren, 255, 255, 255, 255);
    viz_text(ren, tx, ty, "GRADIENT DESCENT STEP   (step %d)", app.steps);
    SDL_SetRenderDrawColor(ren, 220, 220, 230, 255);
    viz_text(ren, tx, ty + 16, "new x = x - lr * slope");
    viz_text(ren, tx, ty + 30, "      = %.4f - %.4f * %.4f", x, app.lr, slope);
    SDL_SetRenderDrawColor(ren, 255, 120, 80, 255);
    viz_text(ren, tx, ty + 44, "      = %.4f   (moves %+.4f)", x + step, step);
    SDL_SetRenderDrawColor(ren, 150, 150, 165, 255);
    viz_text(ren, tx, ty + 62, "learning rate lr = %.4f", app.lr);

    ty += 100;
    SDL_SetRenderDrawColor(ren, 150, 150, 165, 255);
    viz_text(ren, tx, ty,       "drag       move the ball");
    viz_text(ren, tx, ty + 14,  "SPACE      roll downhill / stop");
    viz_text(ren, tx, ty + 28,  "UP/DOWN    learning rate");
    viz_text(ren, tx, ty + 42,  "LEFT/RIGHT h (triangle size)");
    viz_text(ren, tx, ty + 56,  "1 2 3      choose curve");
    if (app.rolling) {
        SDL_SetRenderDrawColor(ren, 255, 120, 80, 255);
        viz_text2(ren, tx, ty + 84, "ROLLING...");
    }

    bool done = viz_maybe_screenshot(ren, &app.args, app.frame++);
    SDL_RenderPresent(ren);
    return done ? SDL_APP_SUCCESS : SDL_APP_CONTINUE;
}

void SDL_AppQuit(void *appstate, SDL_AppResult result) {
    (void)appstate; (void)result;
}
