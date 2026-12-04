"""Backward-compatible entry point for the structured training package."""

from src.train import main


if __name__ == "__main__":
    raise SystemExit(main())
