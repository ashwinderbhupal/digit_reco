# digitrec — Handwritten Digit Recognition from Scratch

A portfolio-grade handwritten-digit recogniser built around a **softmax
regression (multinomial logistic regression) model implemented entirely in
NumPy** — no deep-learning framework touches the core model's forward pass,
loss, or gradients. PyTorch equivalents (a linear softmax model and a small CNN)
are included purely as benchmarks, and two OpenCV demos let you **draw a digit in
the air** or show one to the webcam and watch it get classified live.

The project deliberately favours **clean architecture, correctness, and
documentation** over raw accuracy. The single most important artefact is the
[numerical gradient check](tests/test_gradient_check.py) that proves the
hand-derived backprop is correct.

![demo placeholder](assets/demo.gif)

> _Replace `assets/demo.gif` with a screen recording of the air-drawing canvas._

---

## Highlights

- 🧮 **Softmax regression from scratch in NumPy** — numerically stable softmax,
  cross-entropy loss, fully vectorised analytic backprop, L2 regularisation, and
  mini-batch gradient descent with momentum.
- ✅ **Numerical gradient check** — analytic gradients are verified against
  symmetric finite differences to a relative error below `1e-6`.
- 🔬 **Apples-to-apples comparison** — the same test split scored by the NumPy
  model, a PyTorch softmax model, and a small CNN, with a confusion matrix and
  per-class precision/recall.
- 🎥 **Two OpenCV demos** — an **air-drawing** canvas (trace a digit in the air
  with a coloured object or your fingertip) and a live webcam mode, both using
  MNIST-faithful preprocessing (bounding box → 20×20 fit → centre-of-mass
  centering → stroke dilation → blur) so live accuracy actually holds up. A
  toggleable **debug view** shows the exact 28×28 image the model sees.
- 🛠️ **Engineering hygiene** — typed, documented, PEP 8 code in an installable
  `src/` package, an `argparse` CLI with subcommands, logging, and a `pytest`
  suite.

---

## Project layout

```
digit_reco/
├── src/digitrec/
│   ├── data.py            # MNIST download / IDX parsing / splits (NumPy only)
│   ├── numpy_model.py     # ★ softmax regression from scratch
│   ├── torch_models.py    # PyTorch softmax + small CNN baselines
│   ├── preprocess.py      # MNIST-style centering for live input
│   ├── evaluation.py      # accuracy, confusion matrix, precision/recall
│   ├── predictor.py       # backend-agnostic inference wrapper
│   ├── logging_utils.py   # centralised logging config
│   ├── cli.py             # `digitrec` CLI (train/evaluate/draw/webcam)
│   └── demos/
│       ├── airdraw.py     # air-drawing demo (colour / fingertip tracking)
│       └── webcam.py      # live webcam demo
├── tests/                 # gradient check, softmax stability, data, preprocess
├── models/                # saved weights (.npz / .pt)
├── results/               # evaluation reports (.json / .txt)
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

## Setup

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 2. Install the package (editable) and its dependencies
pip install -e .

# Optional: fingertip tracking for the air-drawing demo (MediaPipe).
# The colour tracker works without this; install the extra only for `--tracker hand`.
pip install -e .[hand]

# Or install just the pinned requirements
pip install -r requirements.txt
```

This installs a `digitrec` console script. MNIST is downloaded automatically on
first use and cached under `data/`.

---

## Usage

The CLI exposes four subcommands.

### Train

```bash
# Train the from-scratch NumPy softmax model (default)
digitrec train --models numpy --epochs 50

# Train the PyTorch baselines
digitrec train --models torch --torch-epochs 10

# Train everything
digitrec train --models all
```

Weights are saved to `models/` (`.npz` for NumPy, `.pt` for PyTorch).

### Evaluate

```bash
digitrec evaluate --models all
```

Prints per-model accuracy, confusion matrix, and per-class precision/recall, and
writes `results/evaluation.json` and `results/evaluation.txt`.

### Demos

#### Air-drawing (`draw`)

Draw a digit **in the air** in front of the webcam and trace its path onto a
canvas. By default the pointer is a **brightly coloured object** (a cap, marker
tip, or sticky note) tracked by HSV colour. Optionally track your **index
fingertip** with MediaPipe instead.

```bash
# Colour tracking (default). Add --calibrate to tune the HSV range live.
digitrec draw --backend numpy --calibrate

# Pass an explicit HSV range instead of calibrating (H in 0–179, S/V in 0–255)
digitrec draw --backend numpy --lower-hsv 35,80,80 --upper-hsv 85,255,255

# Fingertip tracking via MediaPipe (needs `pip install -e .[hand]`;
# falls back to colour tracking if MediaPipe is unavailable)
digitrec draw --backend torch-cnn --tracker hand
```

Controls: **Space** toggles the pen up/down (reposition without drawing), **`p`**
or **Enter** predicts, **`c`** clears, **`d`** toggles the debug view, **`q`**
quits.

> **Tip — calibration.** For colour tracking, run with `--calibrate` and adjust
> the six HSV sliders until *only* your object shows up white in the mask
> preview, then press **Enter**. Bright, saturated objects under even lighting
> track best.

#### Live webcam (`webcam`)

```bash
# Show a digit (dark ink on light paper) in the box
digitrec webcam --backend torch-cnn
```

Controls: **`f`** freezes the prediction (for screenshots), **`d`** toggles the
debug view, **`q`** quits.

#### Debug view

Both demos have a **`d`** toggle that shows the actual **28×28 image fed to the
model**, upscaled beside the live feed. If a digit is misread, this is the
fastest way to see why — you'll see immediately whether it's off-centre, too
thin, inverted, or badly cropped.

Any subcommand accepts `-v/--verbose` for debug logging and `--data-dir` to
override the MNIST cache location.

---

## Results

Measured on the 10,000-image MNIST test set (see `results/evaluation.txt`).

| Model                          | Framework | Test accuracy | Macro-F1 |
| ------------------------------ | --------- | ------------- | -------- |
| Softmax regression (★ scratch) | NumPy     | **92.32%**    | 0.9224   |
| Softmax regression             | PyTorch   | 92.52%        | 0.9242   |
| Small CNN                      | PyTorch   | **99.25%**    | 0.9924   |

The NumPy and PyTorch softmax models land within **0.2%** of each other — exactly
what you'd expect from two correct implementations of the same linear model, and
a strong signal that the hand-rolled backprop is right. The CNN is included to
show the accuracy headroom a non-linear model unlocks on the same data.
_(Regenerate this table with `digitrec evaluate --models all`; full per-class
precision/recall and confusion matrices are written to `results/`.)_

---

## The math behind softmax regression

For an input image flattened to a row vector **x** ∈ ℝ¹ˣᴰ (D = 784), a weight
matrix **W** ∈ ℝᴰˣᶜ, and a bias **b** ∈ ℝᶜ (C = 10), the model computes class
logits and probabilities:

```
z   = x W + b                     # logits, shape (C,)
pₖ  = softmax(z)ₖ = e^{zₖ} / Σⱼ e^{zⱼ}
```

**Numerically stable softmax.** Because `e^{z}` overflows for large logits, we
subtract the per-row maximum before exponentiating. This leaves the result
unchanged (the constant cancels in the ratio) but keeps every exponent ≤ 0:

```
softmax(z)ₖ = e^{zₖ − max(z)} / Σⱼ e^{zⱼ − max(z)}
```

**Cross-entropy loss with L2.** For a batch of N examples with one-hot targets
**Y**:

```
L = −(1/N) Σᵢ Σₖ Yᵢₖ log pᵢₖ  +  (λ/2) ‖W‖²_F
```

**Gradients.** The softmax + cross-entropy pairing yields a famously clean
gradient with respect to the logits, `∂L/∂zᵢ = (pᵢ − Yᵢ) / N`, which propagates
to the parameters as:

```
∂L/∂W = Xᵀ (P − Y) / N  +  λ W
∂L/∂b = Σᵢ (pᵢ − Yᵢ) / N
```

These are exactly the expressions implemented in
[`numpy_model.py`](src/digitrec/numpy_model.py), and the gradient-check test is
what guarantees the code matches the math.

**Optimisation.** Parameters are updated with mini-batch gradient descent and
heavy-ball momentum:

```
v ← μ v − η ∇θ
θ ← θ + v
```

---

## Why MNIST-style preprocessing matters

MNIST digits aren't just "resized to 28×28". Each digit is scaled so its
bounding box fits a **20×20** box, then placed in a 28×28 field translated so its
**centre of mass** sits at the image centre. A naive `resize(img, (28, 28))`
ignores both, so a model trained on MNIST sees out-of-distribution inputs at demo
time and accuracy collapses. The pipeline in
[`preprocess.py`](src/digitrec/preprocess.py) reproduces these steps:

1. Convert to grayscale and threshold (Otsu) to white-on-black (invert if the
   source is dark ink on light paper).
2. Optionally **dilate** the strokes — an air-drawn trail is thinner than an
   MNIST pen stroke, so thickening it closes the train/serve gap.
3. Find the digit's bounding box from the largest contour and crop tightly.
4. Aspect-preserving resize so the longer side is 20 px.
5. Paste into a 28×28 canvas.
6. Shift by the centre-of-mass offset so the digit is centred like MNIST — the
   single biggest fix for live accuracy.
7. Optionally apply a light **Gaussian blur** to anti-alias the strokes, then
   normalise to `[0, 1]` (the same `/255` scaling used in training).

The `draw` and `webcam` demos pass slightly different options into this one
pipeline (the air-drawing trail is already clean and binary, so it is dilated and
blurred; the webcam frame is thresholded from the raw image), but both end at the
identical MNIST-style 28×28 tensor. A regression test
([`test_pipeline_mnist.py`](tests/test_pipeline_mnist.py)) feeds real MNIST test
images back through the pipeline and confirms the trained model still classifies
them — i.e. the pipeline is label-preserving on already-MNIST-formatted input.

---

## Testing

```bash
pytest
```

The suite covers:

- **`test_gradient_check.py`** — analytic vs. finite-difference gradients (the
  key correctness test).
- **`test_softmax.py`** — softmax stability with extreme logits, shift
  invariance, and loss-decreases-during-training sanity checks.
- **`test_data.py`** — IDX parsing round-trips and split shapes/normalisation
  (no network access required).
- **`test_preprocess.py`** — centre-of-mass centering, the 20×20 fit contract,
  and the stroke-dilation / blur options.
- **`test_pipeline_mnist.py`** — the preprocessing pipeline is label-preserving
  on real MNIST digits (skips if the data/model are absent).
- **`test_airdraw.py`** — the air-drawing colour pointer tracker (no camera
  required).

---

## License

MIT.
