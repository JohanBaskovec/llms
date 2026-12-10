#!/usr/bin/env bash
# Downloads the MNIST handwritten digits (Yann LeCun, Corinna Cortes and
# Christopher Burges; CC BY-SA 3.0) into data/mnist, and makes a smaller copy
# in data/mnist-web for the browser build (the full set is ~55 MB).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/mnist data/mnist-web
MIRRORS=(https://storage.googleapis.com/cvdf-datasets/mnist https://ossci-datasets.s3.amazonaws.com/mnist)
FILES=(train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte)

for f in "${FILES[@]}"; do
  if [ -f "data/mnist/$f" ]; then echo "have $f"; continue; fi
  for m in "${MIRRORS[@]}"; do
    echo "downloading $f from $m"
    if curl -fsSL --retry 3 "$m/$f.gz" -o "data/mnist/$f.gz"; then break; fi
  done
  gunzip -f "data/mnist/$f.gz"
done

# Web subset: the files are a small header followed by one record after
# another, so the first N records are just the first bytes of the file.
# (The loader reads however many complete records a file holds.)
TRAIN=8000; TEST=2000
head -c $((16 + 784 * TRAIN)) data/mnist/train-images-idx3-ubyte > data/mnist-web/train-images-idx3-ubyte
head -c $((8 + TRAIN))        data/mnist/train-labels-idx1-ubyte > data/mnist-web/train-labels-idx1-ubyte
head -c $((16 + 784 * TEST))  data/mnist/t10k-images-idx3-ubyte  > data/mnist-web/t10k-images-idx3-ubyte
head -c $((8 + TEST))         data/mnist/t10k-labels-idx1-ubyte  > data/mnist-web/t10k-labels-idx1-ubyte
echo "done: data/mnist (60000 + 10000 digits), data/mnist-web ($TRAIN + $TEST)"
