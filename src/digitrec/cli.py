"""Command-line interface for digitrec.

Subcommands
-----------
* ``train``    -- train the NumPy softmax model and/or the PyTorch baselines.
* ``evaluate`` -- evaluate saved models on the MNIST test split and save a report.
* ``draw``     -- launch the air-drawing demo (draw a digit in the air).
* ``webcam``   -- launch the live webcam demo.

Examples::

    digitrec train --models all --epochs 30
    digitrec evaluate --models all
    digitrec draw --backend numpy --tracker color --calibrate
    digitrec draw --backend torch-cnn --tracker hand
    digitrec webcam --backend torch-cnn
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .logging_utils import configure_logging, get_logger

logger = get_logger(__name__)

# Default weight locations relative to the project root.
_ROOT = Path(__file__).resolve().parents[2]
_MODELS_DIR = _ROOT / "models"
_RESULTS_DIR = _ROOT / "results"

NUMPY_PATH = _MODELS_DIR / "numpy_softmax.npz"
TORCH_SOFTMAX_PATH = _MODELS_DIR / "torch_softmax.pt"
TORCH_CNN_PATH = _MODELS_DIR / "torch_cnn.pt"

_BACKEND_TO_PATH = {
    "numpy": NUMPY_PATH,
    "torch-softmax": TORCH_SOFTMAX_PATH,
    "torch-cnn": TORCH_CNN_PATH,
}


# --------------------------------------------------------------------------- #
# train
# --------------------------------------------------------------------------- #
def _cmd_train(args: argparse.Namespace) -> None:
    from .data import load_mnist
    from .numpy_model import SoftmaxRegression

    want = _expand_models(args.models)

    if "numpy" in want:
        ds = load_mnist(args.data_dir, flatten=True)
        logger.info("Training NumPy softmax regression ...")
        model = SoftmaxRegression(ds.num_features, l2=args.l2)
        model.fit(
            ds.x_train, ds.y_train,
            x_val=ds.x_val, y_val=ds.y_val,
            epochs=args.epochs, batch_size=args.batch_size,
            learning_rate=args.lr, momentum=args.momentum,
            lr_decay=args.lr_decay,
        )
        model.save(NUMPY_PATH)
        test_acc = float((model.predict(ds.x_test) == ds.y_test).mean())
        logger.info("NumPy softmax test accuracy: %.4f", test_acc)

    if want & {"torch-softmax", "torch-cnn"}:
        from .torch_models import (
            SmallCNN, TorchSoftmax, save_torch_model,
            torch_accuracy, train_torch_model,
        )

        if "torch-softmax" in want:
            ds = load_mnist(args.data_dir, flatten=True)
            logger.info("Training PyTorch softmax ...")
            net = train_torch_model(
                TorchSoftmax(ds.num_features), ds.x_train, ds.y_train,
                x_val=ds.x_val, y_val=ds.y_val,
                epochs=args.torch_epochs, batch_size=args.batch_size,
                learning_rate=args.torch_lr, weight_decay=args.l2,
            )
            save_torch_model(net, TORCH_SOFTMAX_PATH)
            logger.info(
                "Torch softmax test accuracy: %.4f",
                torch_accuracy(net, ds.x_test, ds.y_test),
            )

        if "torch-cnn" in want:
            ds = load_mnist(args.data_dir, flatten=False)
            logger.info("Training PyTorch CNN ...")
            net = train_torch_model(
                SmallCNN(), ds.x_train, ds.y_train,
                x_val=ds.x_val, y_val=ds.y_val,
                epochs=args.torch_epochs, batch_size=args.batch_size,
                learning_rate=args.torch_lr,
            )
            save_torch_model(net, TORCH_CNN_PATH)
            logger.info(
                "Torch CNN test accuracy: %.4f",
                torch_accuracy(net, ds.x_test, ds.y_test),
            )


# --------------------------------------------------------------------------- #
# evaluate
# --------------------------------------------------------------------------- #
def _cmd_evaluate(args: argparse.Namespace) -> None:
    from .data import load_mnist
    from .evaluation import evaluate_predictions, format_report, save_reports

    want = _expand_models(args.models)
    reports = []

    if "numpy" in want and NUMPY_PATH.exists():
        from .numpy_model import SoftmaxRegression

        ds = load_mnist(args.data_dir, flatten=True)
        model = SoftmaxRegression.load(NUMPY_PATH)
        preds = model.predict(ds.x_test)
        reports.append(evaluate_predictions("numpy-softmax", ds.y_test, preds))

    torch_backends = [b for b in ("torch-softmax", "torch-cnn") if b in want]
    torch_backends = [b for b in torch_backends if _BACKEND_TO_PATH[b].exists()]
    if torch_backends:
        from .torch_models import (
            SmallCNN, TorchSoftmax, load_torch_model, torch_predict,
        )

        for backend in torch_backends:
            conv = backend == "torch-cnn"
            ds = load_mnist(args.data_dir, flatten=not conv)
            net = SmallCNN() if conv else TorchSoftmax()
            net = load_torch_model(net, _BACKEND_TO_PATH[backend])
            preds = torch_predict(net, ds.x_test)
            reports.append(evaluate_predictions(backend, ds.y_test, preds))

    if not reports:
        logger.error("No trained models found. Run `digitrec train` first.")
        return

    for report in reports:
        print(format_report(report))
        print()
    save_reports(reports, _RESULTS_DIR / "evaluation.json")


# --------------------------------------------------------------------------- #
# draw / webcam
# --------------------------------------------------------------------------- #
def _cmd_draw(args: argparse.Namespace) -> None:
    import cv2

    from .demos import airdraw
    from .predictor import Predictor

    path = _BACKEND_TO_PATH[args.backend]
    if not path.exists():
        logger.error("Model not found at %s; run `digitrec train` first.", path)
        return

    lower, upper = args.lower_hsv, args.upper_hsv
    if args.calibrate:
        cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            logger.error("Could not open webcam at index %d", args.camera)
            return
        lower, upper = airdraw.calibrate_color(cap, lower, upper)
        cap.release()
        cv2.destroyAllWindows()

    tracker = airdraw.make_tracker(args.tracker, lower_hsv=lower, upper_hsv=upper)
    airdraw.run(
        Predictor.from_path(args.backend, path),
        tracker=tracker,
        camera_index=args.camera,
    )


def _cmd_webcam(args: argparse.Namespace) -> None:
    from .demos import webcam
    from .predictor import Predictor

    path = _BACKEND_TO_PATH[args.backend]
    if not path.exists():
        logger.error("Model not found at %s; run `digitrec train` first.", path)
        return
    webcam.run(Predictor.from_path(args.backend, path), camera_index=args.camera)


# --------------------------------------------------------------------------- #
# helpers / parser
# --------------------------------------------------------------------------- #
def _expand_models(value: str) -> set[str]:
    """Expand the ``--models`` argument into a set of backend names."""
    if value == "all":
        return {"numpy", "torch-softmax", "torch-cnn"}
    if value == "torch":
        return {"torch-softmax", "torch-cnn"}
    return {value}


def _parse_hsv(value: str) -> tuple[int, int, int]:
    """Parse a ``"H,S,V"`` string into an integer triple (H in [0, 179])."""
    parts = value.split(",")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("HSV must be 'H,S,V' (e.g. 35,80,80)")
    try:
        h, s, v = (int(p) for p in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("HSV components must be integers") from exc
    if not (0 <= h <= 179 and 0 <= s <= 255 and 0 <= v <= 255):
        raise argparse.ArgumentTypeError("H in [0,179], S/V in [0,255]")
    return h, s, v


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level argument parser with all subcommands."""
    parser = argparse.ArgumentParser(
        prog="digitrec",
        description="Handwritten digit recognition (NumPy softmax + PyTorch baselines).",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable debug logging."
    )
    parser.add_argument(
        "--data-dir", type=Path, default=None,
        help="Directory for MNIST cache (defaults to the package data dir).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # train
    p_train = sub.add_parser("train", help="Train models and save weights.")
    p_train.add_argument(
        "--models", default="numpy",
        choices=["numpy", "torch-softmax", "torch-cnn", "torch", "all"],
        help="Which model(s) to train.",
    )
    p_train.add_argument("--epochs", type=int, default=50, help="NumPy model epochs.")
    p_train.add_argument("--torch-epochs", type=int, default=10, help="Torch epochs.")
    p_train.add_argument("--batch-size", type=int, default=128)
    p_train.add_argument("--lr", type=float, default=0.1, help="NumPy learning rate.")
    p_train.add_argument("--torch-lr", type=float, default=1e-3)
    p_train.add_argument("--momentum", type=float, default=0.9)
    p_train.add_argument("--lr-decay", type=float, default=0.99)
    p_train.add_argument("--l2", type=float, default=1e-4, help="L2 regularisation.")
    p_train.set_defaults(func=_cmd_train)

    # evaluate
    p_eval = sub.add_parser("evaluate", help="Evaluate saved models on the test split.")
    p_eval.add_argument(
        "--models", default="all",
        choices=["numpy", "torch-softmax", "torch-cnn", "torch", "all"],
    )
    p_eval.set_defaults(func=_cmd_evaluate)

    # draw (air-drawing)
    p_draw = sub.add_parser(
        "draw",
        help="Air-drawing demo: draw a digit in the air via the webcam.",
    )
    p_draw.add_argument(
        "--backend", default="numpy",
        choices=["numpy", "torch-softmax", "torch-cnn"],
    )
    p_draw.add_argument(
        "--tracker", default="color", choices=["color", "hand"],
        help="Pointer tracker: 'color' (HSV blob) or 'hand' (MediaPipe fingertip).",
    )
    p_draw.add_argument(
        "--lower-hsv", type=_parse_hsv, default=(35, 80, 80),
        help="Lower HSV bound 'H,S,V' for the colour tracker (default: 35,80,80).",
    )
    p_draw.add_argument(
        "--upper-hsv", type=_parse_hsv, default=(85, 255, 255),
        help="Upper HSV bound 'H,S,V' for the colour tracker (default: 85,255,255).",
    )
    p_draw.add_argument(
        "--calibrate", action="store_true",
        help="Tune the colour range with live trackbars before drawing.",
    )
    p_draw.add_argument("--camera", type=int, default=0, help="Camera device index.")
    p_draw.set_defaults(func=_cmd_draw)

    # webcam
    p_cam = sub.add_parser("webcam", help="Live webcam demo.")
    p_cam.add_argument(
        "--backend", default="numpy",
        choices=["numpy", "torch-softmax", "torch-cnn"],
    )
    p_cam.add_argument("--camera", type=int, default=0, help="Camera device index.")
    p_cam.set_defaults(func=_cmd_webcam)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Args:
        argv: Optional argument list (defaults to ``sys.argv``).

    Returns:
        Process exit code.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(logging.DEBUG if args.verbose else logging.INFO)
    if args.data_dir is None:
        from .data import DEFAULT_DATA_DIR

        args.data_dir = DEFAULT_DATA_DIR
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
