# digitrec — Handwritten Digit Recognition from Scratch

A portfolio-grade handwritten-digit recogniser built around a **softmax
regression (multinomial logistic regression) model implemented entirely in
NumPy** — no deep-learning framework touches the core model's forward pass,
loss, or gradients. PyTorch equivalents (a linear softmax model and a small CNN)
are included purely as benchmarks, and two OpenCV demos let you draw or show a
digit and watch it get classified live.

The project deliberately favours **clean architecture, correctness, and
documentation** over raw accuracy. The single most important artefact is the
[numerical gradient check](tests/test_gradient_check.py) that proves the
hand-derived backprop is correct.

![demo placeholder](assets/demo.gif)

> _Replace `assets/demo.gif` with a screen recording of the drawing canvas._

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
- 🎥 **Two OpenCV demos** — a mouse drawing canvas and a live webcam mode, both
  using MNIST-faithful preprocessing (bounding box → 20×20 fit → centre-of-mass
  centering) so live accuracy actually holds up.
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
│       ├── draw.py        # mouse drawing-canvas demo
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

```bash
# Mouse drawing canvas (draw, press 'p' to predict, 'c' to clear, 'q' to quit)
digitrec draw --backend numpy

# Live webcam (show a digit in the box; 'f' to freeze, 'q' to quit)
digitrec webcam --backend torch-cnn
```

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

1. Convert to grayscale and threshold (Otsu).
2. Find the digit's bounding box from the largest contour.
3. Aspect-preserving resize so the longer side is 20 px.
4. Paste into a 28×28 canvas.
5. Shift by the centre-of-mass offset so the digit is centred like MNIST.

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
- **`test_preprocess.py`** — centre-of-mass centering and the 20×20 fit
  contract.

---

## License

MIT.
