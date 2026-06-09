"""Centralised logging configuration for the :mod:`digitrec` package.

Every module obtains its logger through :func:`get_logger` so that CLI entry
points can configure verbosity once via :func:`configure_logging`.
"""

from __future__ import annotations

import logging
import sys

_DEFAULT_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATE_FORMAT = "%H:%M:%S"
_CONFIGURED = False


def configure_logging(level: int | str = logging.INFO) -> None:
    """Configure the root ``digitrec`` logger exactly once.

    Args:
        level: Logging level as an ``int`` (e.g. ``logging.DEBUG``) or the
            equivalent string name (e.g. ``"DEBUG"``).
    """
    global _CONFIGURED
    if isinstance(level, str):
        level = logging.getLevelName(level.upper())

    root = logging.getLogger("digitrec")
    root.setLevel(level)

    if not root.handlers:
        handler = logging.StreamHandler(stream=sys.stderr)
        handler.setFormatter(logging.Formatter(_DEFAULT_FORMAT, _DATE_FORMAT))
        root.addHandler(handler)
    else:
        for handler in root.handlers:
            handler.setLevel(level)

    root.propagate = False
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced child logger, configuring defaults on first use.

    Args:
        name: Dotted module name, typically ``__name__``.

    Returns:
        A :class:`logging.Logger` under the ``digitrec`` namespace.
    """
    if not _CONFIGURED:
        configure_logging()
    if name == "__main__" or not name.startswith("digitrec"):
        name = f"digitrec.{name.rsplit('.', 1)[-1]}"
    return logging.getLogger(name)
