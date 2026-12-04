"""Backward-compatible entry point for the standalone evaluator."""

from src.evaluate import *  # noqa: F403
from src.evaluate import run


if __name__ == "__main__":
    raise SystemExit(run())
