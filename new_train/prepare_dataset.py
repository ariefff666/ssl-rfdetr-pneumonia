"""Backward-compatible entry point for the dataset preparation package."""

from src.prepare_dataset import *  # noqa: F403
from src.prepare_dataset import main


if __name__ == "__main__":
    raise SystemExit(main())
