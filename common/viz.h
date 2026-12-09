// viz.h - small helpers shared by all lessons: plotting, colors, random numbers.
// Header-only on purpose: just #include "viz.h" and go.
#ifndef VIZ_H
#define VIZ_H

#include <SDL3/SDL.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

// ---------------------------------------------------------------------------
// Random numbers (xorshift64*). We want reproducible runs, so no rand().
// ---------------------------------------------------------------------------
typedef struct { uint64_t s; } Rng;

static inline uint32_t rng_u32(Rng *r) {
    r->s ^= r->s >> 12; r->s ^= r->s << 25; r->s ^= r->s >> 27;
    return (uint32_t)((r->s * 0x2545F4914F6CDD1DULL) >> 32);
}
static inline float rng_uniform(Rng *r, float lo, float hi) {
    return lo + (hi - lo) * (rng_u32(r) / 4294967296.0f);
}
// Standard normal (mean 0, std 1) via Box-Muller.
static inline float rng_normal(Rng *r) {
    float u1 = rng_uniform(r, 1e-7f, 1.0f), u2 = rng_uniform(r, 0.0f, 1.0f);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
}

// ---------------------------------------------------------------------------
// Plot: a screen rectangle that maps a data range onto pixels.
// ---------------------------------------------------------------------------
typedef struct {
    SDL_FRect rect;            // where on screen
    float xmin, xmax, ymin, ymax; // data range shown
} Plot;

static inline float plot_sx(const Plot *p, float x) {
    return p->rect.x + (x - p->xmin) / (p->xmax - p->xmin) * p->rect.w;
}
static inline float plot_sy(const Plot *p, float y) { // y grows upward
    return p->rect.y + p->rect.h - (y - p->ymin) / (p->ymax - p->ymin) * p->rect.h;
}
static inline float plot_dx(const Plot *p, float sx) { // screen -> data
    return p->xmin + (sx - p->rect.x) / p->rect.w * (p->xmax - p->xmin);
}
static inline float plot_dy(const Plot *p, float sy) {
    return p->ymin + (p->rect.y + p->rect.h - sy) / p->rect.h * (p->ymax - p->ymin);
}
static inline bool plot_contains(const Plot *p, float sx, float sy) {
    return sx >= p->rect.x && sx < p->rect.x + p->rect.w &&
           sy >= p->rect.y && sy < p->rect.y + p->rect.h;
}

// Line in data coordinates, clipped to the plot rectangle.
static inline void plot_line(SDL_Renderer *r, const Plot *p, float x0, float y0, float x1, float y1) {
    float ax = plot_sx(p, x0), ay = plot_sy(p, y0), bx = plot_sx(p, x1), by = plot_sy(p, y1);
    float rx = p->rect.x, ry = p->rect.y, rw = p->rect.w, rh = p->rect.h;
    int ix0 = (int)ax, iy0 = (int)ay, ix1 = (int)bx, iy1 = (int)by;
    // SDL does the clipping for us with integer coordinates.
    SDL_Rect clip = { (int)rx, (int)ry, (int)rw, (int)rh };
    if (fabsf(ax) > 1e6f || fabsf(ay) > 1e6f || fabsf(bx) > 1e6f || fabsf(by) > 1e6f) return;
    if (SDL_GetRectAndLineIntersection(&clip, &ix0, &iy0, &ix1, &iy1))
        SDL_RenderLine(r, (float)ix0, (float)iy0, (float)ix1, (float)iy1);
}

// Small filled square at a data point.
static inline void plot_point(SDL_Renderer *r, const Plot *p, float x, float y, float size) {
    float sx = plot_sx(p, x), sy = plot_sy(p, y);
    if (!plot_contains(p, sx, sy)) return;
    SDL_FRect q = { sx - size / 2, sy - size / 2, size, size };
    SDL_RenderFillRect(r, &q);
}

// Filled circle in screen coordinates.
static inline void viz_fill_circle(SDL_Renderer *r, float cx, float cy, float rad) {
    for (float dy = -rad; dy <= rad; dy += 1) {
        float dx = sqrtf(rad * rad - dy * dy);
        SDL_RenderLine(r, cx - dx, cy + dy, cx + dx, cy + dy);
    }
}

// Arrow from (x0,y0) to (x1,y1) in screen coordinates.
static inline void viz_arrow(SDL_Renderer *r, float x0, float y0, float x1, float y1, float head) {
    float dx = x1 - x0, dy = y1 - y0, len = sqrtf(dx * dx + dy * dy);
    if (len < 1) return;
    dx /= len; dy /= len;
    for (int k = -1; k <= 1; k++) // 3px thick shaft
        SDL_RenderLine(r, x0 - dy * k, y0 + dx * k, x1 - dy * k, y1 + dx * k);
    if (head > len) head = len;
    for (float t = -0.5f; t <= 0.5f; t += 0.05f)
        SDL_RenderLine(r, x1, y1, x1 - head * (dx - t * dy), y1 - head * (dy + t * dx));
}

// ---------------------------------------------------------------------------
// Text (SDL3's built-in 8x8 debug font) with printf formatting.
// ---------------------------------------------------------------------------
static inline void viz_text(SDL_Renderer *r, float x, float y, const char *fmt, ...) {
    char buf[512];
    va_list ap; va_start(ap, fmt); vsnprintf(buf, sizeof buf, fmt, ap); va_end(ap);
    SDL_RenderDebugText(r, x, y, buf);
}
// Same, drawn at 2x size (for titles).
static inline void viz_text2(SDL_Renderer *r, float x, float y, const char *fmt, ...) {
    char buf[512];
    va_list ap; va_start(ap, fmt); vsnprintf(buf, sizeof buf, fmt, ap); va_end(ap);
    SDL_SetRenderScale(r, 2, 2);
    SDL_RenderDebugText(r, x / 2, y / 2, buf);
    SDL_SetRenderScale(r, 1, 1);
}

// Frame + title + axis labels for a plot.
static inline void plot_frame(SDL_Renderer *r, const Plot *p, const char *title,
                              const char *xlabel, const char *ylabel) {
    SDL_SetRenderDrawColor(r, 90, 90, 110, 255);
    SDL_RenderRect(r, &p->rect);
    // zero axes if visible
    SDL_SetRenderDrawColor(r, 60, 60, 75, 255);
    if (p->xmin < 0 && p->xmax > 0) plot_line(r, p, 0, p->ymin, 0, p->ymax);
    if (p->ymin < 0 && p->ymax > 0) plot_line(r, p, p->xmin, 0, p->xmax, 0);
    SDL_SetRenderDrawColor(r, 220, 220, 230, 255);
    if (title) viz_text2(r, p->rect.x, p->rect.y - 22, "%s", title);
    SDL_SetRenderDrawColor(r, 150, 150, 165, 255);
    if (xlabel) viz_text(r, p->rect.x + p->rect.w - 8 * (float)strlen(xlabel), p->rect.y + p->rect.h + 4, "%s", xlabel);
    if (ylabel) viz_text(r, p->rect.x + 4, p->rect.y + 4, "%s", ylabel);
    viz_text(r, p->rect.x, p->rect.y + p->rect.h + 4, "%g", p->xmin);
}

// ---------------------------------------------------------------------------
// Colors
// ---------------------------------------------------------------------------
// Viridis colormap, t in [0,1] -> RGB bytes (polynomial fit, good enough).
static inline void viridis(float t, uint8_t *rgb) {
    t = t < 0 ? 0 : t > 1 ? 1 : t;
    static const float c[7][3] = {
        { 0.2777273f,  0.0054073f,   0.3340998f}, { 0.1050930f,  1.4046135f,   1.3845902f},
        {-0.3308618f,  0.2148476f,   0.0950952f}, {-4.6342305f, -5.7991010f, -19.3324410f},
        { 6.2282699f, 14.1799334f,  56.6905526f}, { 4.7763850f,-13.7451454f, -65.3530326f},
        {-5.4354559f,  4.6458526f,  26.3124352f}};
    for (int k = 0; k < 3; k++) {
        float v = c[6][k];
        for (int i = 5; i >= 0; i--) v = c[i][k] + t * v;
        rgb[k] = (uint8_t)(255.0f * (v < 0 ? 0 : v > 1 ? 1 : v));
    }
}

// ---------------------------------------------------------------------------
// Headless screenshots:  ./lesson --shot out.bmp --frames 300
// Runs N frames, saves the last one, and exits. Handy for checking the
// visuals without a screen (combine with SDL_VIDEO_DRIVER=offscreen).
// ---------------------------------------------------------------------------
typedef struct { const char *shot_path; int shot_frames; } VizArgs;

static inline VizArgs viz_parse_args(int argc, char **argv) {
    VizArgs a = { NULL, 120 };
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--shot") && i + 1 < argc) a.shot_path = argv[++i];
        else if (!strcmp(argv[i], "--frames") && i + 1 < argc) a.shot_frames = atoi(argv[++i]);
    }
    return a;
}

// Call after drawing, before SDL_RenderPresent. Returns true if the app should quit.
static inline bool viz_maybe_screenshot(SDL_Renderer *r, const VizArgs *a, int frame) {
    if (!a->shot_path || frame < a->shot_frames) return false;
    SDL_Surface *s = SDL_RenderReadPixels(r, NULL);
    if (s) { SDL_SaveBMP(s, a->shot_path); SDL_DestroySurface(s); }
    else SDL_Log("screenshot failed: %s", SDL_GetError());
    return true;
}

#endif
