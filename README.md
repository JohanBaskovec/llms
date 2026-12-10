# LLMs from scratch, in C

Learning how neural networks and language models work by building them from
nothing: plain C, no ML libraries, with SDL3 for live visualizations.

## Build & run

```bash
cmake -B build
cmake --build build -j
./build/00_slopes
```

Lesson 05 needs the MNIST digits: run `scripts/get_mnist.sh` once (before
building, so the web build can pack them in).

If SDL3 isn't installed, CMake downloads and builds it automatically (needs
the usual SDL build deps: on Debian/Ubuntu `libx11-dev libxext-dev
libxcursor-dev libxrandr-dev libxi-dev libwayland-dev libxkbcommon-dev` etc.,
see https://wiki.libsdl.org/SDL3/README-linux).

### In the browser (Emscripten)

```bash
emcmake cmake -B build-web
cmake --build build-web -j
python3 -m http.server -d build-web 8000
```

Then open http://localhost:8000/01_neuron.html. (It has to be served over
HTTP, opening the .html file directly won't load the .wasm.) Lessons use
SDL3's main callbacks (`SDL_AppInit` / `SDL_AppIterate` / ...) instead of a
`while` loop, which is what lets the same code run natively and in a browser.

### GitHub Pages

`.github/workflows/pages.yml` builds all lessons with Emscripten on every
push to `main` and publishes them with the landing page `web/index.html`
(add a link there for each new lesson). One-time setup: repository
Settings → Pages → Source: **GitHub Actions**.

### Screenshots

Every lesson also takes `--shot out.bmp --frames N` to save a screenshot
after N frames and exit (works headless with `SDL_VIDEO_DRIVER=offscreen`).

## Roadmap

| #  | Lesson | Big idea | Visualization |
|----|--------|----------|---------------|
| 00 | Slopes | functions, slopes, derivatives, walking downhill | ball rolling down a curve |
| 01 | One neuron | loss, gradient, gradient descent | line fitting + loss landscape |
| 02 | Autograd | computation graphs, backprop via chain rule | the graph with values & gradients |
| 03 | Multi-layer perceptron | nonlinearity, hidden layers | decision boundary on 2D spirals |
| 04 | Tensors | matrices, matrix multiplication, autograd on grids | hover-able matmul + engine race on the spiral |
| 05 | Handwritten digits | softmax, cross-entropy, batches, test set | draw a digit, live probabilities, learned filters |
| 06 | Bigram language model | tokens, next-token prediction, sampling | the bigram probability matrix |
| 07 | Embeddings + MLP LM | embeddings, context windows | 2D embedding map of characters |
| 08 | Self-attention | queries, keys, values, masking | live attention heatmaps |
| 09 | A tiny GPT | transformer blocks, layer norm, residuals | training a Shakespeare-speaking model |

## Lessons

- [`lessons/00_slopes`](lessons/00_slopes/README.md): start here. What a
  slope and a derivative are, and gradient descent with one knob.
- [`lessons/01_neuron`](lessons/01_neuron/main.c): one neuron `y = w*x + b`
  fit by gradient descent. Click the loss landscape to start anywhere, crank
  the learning rate up until it diverges.
- [`lessons/02_autograd`](lessons/02_autograd/README.md): backpropagation.
  A small engine ([`common/autograd.h`](common/autograd.h)) that computes
  every slope automatically, shown step by step.
- [`lessons/03_mlp`](lessons/03_mlp/README.md): a neural network with
  hidden layers learns to separate spirals; every neuron's output is drawn.
- [`lessons/04_tensors`](lessons/04_tensors/README.md): the same network,
  computed with whole grids at once ([`common/tensor.h`](common/tensor.h)).
  Matrix multiplication explained, and a speed race between the two engines.
- [`lessons/05_digits`](lessons/05_digits/README.md): recognise handwritten
  digits (draw your own). Softmax, cross-entropy, batches, test set. Needs
  `scripts/get_mnist.sh` once.
