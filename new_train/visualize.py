"""Backward-compatible entry point for the visualization package."""

from src.visualize import *  # noqa: F403
from src.visualize import main


if __name__ == "__main__":
    raise SystemExit(main())
