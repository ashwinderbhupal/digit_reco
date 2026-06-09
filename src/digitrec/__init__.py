"""digitrec: handwritten-digit recognition with a from-scratch NumPy softmax model.

The package bundles:

* :mod:`digitrec.numpy_model` -- multinomial logistic regression implemented
  purely in NumPy (stable softmax, cross-entropy, analytic backprop, L2, and
  mini-batch gradient descent with momentum).
* :mod:`digitrec.torch_models` -- PyTorch equivalents (a linear softmax model
  and a small CNN) used as a comparison baseline.
* :mod:`digitrec.data` -- MNIST download / parsing / splitting.
* :mod:`digitrec.preprocess` -- MNIST-style centering of arbitrary digit images.
* :mod:`digitrec.evaluation` -- shared accuracy / confusion-matrix reporting.
* :mod:`digitrec.demos` -- OpenCV drawing-canvas and webcam demos.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
