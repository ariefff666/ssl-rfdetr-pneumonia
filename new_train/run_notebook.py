"""Launch a configured torchrun experiment and stream its progress to Kaggle."""

from __future__ import annotations

import argparse
import os
import re
import select
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

try:
    import fcntl
    import pty
    import termios
except ImportError:  # Windows fallback for local inspection of command construction.
    fcntl = pty = termios = None


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
FRACTIONS = (0.25, 0.50, 0.75, 1.0)
ANSI_ESCAPE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*(?:\x07|\x1b\\))")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=PIPELINE_ROOT / "configs/rfdetr_research.yaml"
    )
    parser.add_argument("--mode", choices=("baseline", "ssl", "supervised"), required=True)
    parser.add_argument("--fraction", type=float, choices=FRACTIONS, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--ssl-checkpoint", type=Path)
    parser.add_argument("--supervised-checkpoint", type=Path)
    parser.add_argument("--no-wandb", action="store_true")
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to read the research YAML config") from exc
    with path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Config {path} must contain a YAML mapping")
    required = {
        "distributed": ("processes", "omp_threads"),
        "training": (
            "epochs", "session_epochs", "session_minutes", "batch_size",
            "grad_accum_steps", "resolution", "num_workers", "seed",
        ),
        "logging": ("wandb", "project", "entity"),
    }
    for section, keys in required.items():
        values = config.get(section)
        if not isinstance(values, dict) or any(key not in values for key in keys):
            raise ValueError(f"Config {path} is missing values in [{section}]")
    if config["distributed"]["processes"] < 1:
        raise ValueError("[distributed].processes must be at least 1")
    if config["training"]["num_workers"] < 0:
        raise ValueError("[training].num_workers cannot be negative")
    return config


def build_command(args: argparse.Namespace, config: dict[str, Any]) -> list[str]:
    training = config["training"]
    distributed = config["distributed"]
    logging = config["logging"]
    command = [
        sys.executable, "-u", "-m", "torch.distributed.run",
        "--standalone", "--nnodes=1",
        f"--nproc_per_node={distributed['processes']}",
        "--module", "new_train.train",
        "--mode", args.mode,
        "--dataset-dir", str(args.dataset_dir.resolve()),
        "--output-dir", str(
            args.output_root / f"frac{int(args.fraction * 100):03d}" / args.mode
            / f"seed{training['seed']}"
        ),
        "--fraction", str(args.fraction),
        "--epochs", str(training["epochs"]),
        "--session-epochs", str(training["session_epochs"]),
        "--session-minutes", str(training["session_minutes"]),
        "--batch-size", str(training["batch_size"]),
        "--grad-accum-steps", str(training["grad_accum_steps"]),
        "--resolution", str(training["resolution"]),
        "--num-workers", str(training["num_workers"]),
        "--seed", str(training["seed"]),
    ]
    if args.mode == "ssl":
        if args.ssl_checkpoint is None or not args.ssl_checkpoint.is_file():
            raise FileNotFoundError("Mode ssl requires --ssl-checkpoint pointing to the P16 backbone")
        command.extend(("--ssl-checkpoint", str(args.ssl_checkpoint.resolve())))
    elif args.ssl_checkpoint is not None:
        raise ValueError("--ssl-checkpoint can only be used with --mode ssl")
    if args.mode == "supervised":
        if args.supervised_checkpoint is not None:
            if not args.supervised_checkpoint.is_file():
                raise FileNotFoundError(args.supervised_checkpoint)
            command.extend(("--supervised-checkpoint", str(args.supervised_checkpoint.resolve())))
    elif args.supervised_checkpoint is not None:
        raise ValueError("--supervised-checkpoint can only be used with --mode supervised")
    if args.no_wandb or not logging["wandb"]:
        command.append("--no-wandb")
    else:
        command.extend(("--wandb-project", logging["project"]))
        if logging["entity"]:
            command.extend(("--wandb-entity", logging["entity"]))
    return command


def _clean_terminal_text(value: bytes) -> str:
    decoded = value.decode("utf-8", errors="replace")
    return ANSI_ESCAPE.sub("", decoded).replace("\x00", "")


def _take_terminal_records(pending: bytearray) -> list[tuple[bytes, bool]]:
    """Return complete terminal records; bool is True for carriage-return progress."""
    records: list[tuple[bytes, bool]] = []
    start = index = 0
    while index < len(pending):
        byte = pending[index]
        if byte == 13:
            if index + 1 == len(pending):
                break
            if pending[index + 1] == 10:
                records.append((bytes(pending[start:index]), False))
                index += 2
            else:
                records.append((bytes(pending[start:index]), True))
                index += 1
            start = index
        elif byte == 10:
            records.append((bytes(pending[start:index]), False))
            index += 1
            start = index
        else:
            index += 1
    if start:
        del pending[:start]
    return records


def run_with_pty(command: list[str], cwd: Path, environment: dict[str, str], log_path: Path) -> int:
    """Use a pseudo-terminal so tqdm/Lightning emit interactive progress in notebook cells."""
    if pty is None or fcntl is None or termios is None:
        return run_with_pipe(command, cwd, environment, log_path)

    master_fd, slave_fd = pty.openpty()
    try:
        fcntl.ioctl(slave_fd, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 140, 0, 0))
        process = subprocess.Popen(
            command, cwd=cwd, env=environment,
            stdin=slave_fd, stdout=slave_fd, stderr=slave_fd, close_fds=True,
        )
    finally:
        os.close(slave_fd)

    pending = bytearray()
    latest_progress = ""
    last_printed_progress = ""
    last_progress_print = time.monotonic()
    last_activity = last_progress_print
    last_heartbeat = last_progress_print
    with log_path.open("ab", buffering=0) as log:
        while True:
            ready, _, _ = select.select([master_fd], [], [], 0.5)
            if ready:
                try:
                    chunk = os.read(master_fd, 65536)
                except OSError:
                    chunk = b""
                if not chunk:
                    break
                if chunk:
                    last_activity = time.monotonic()
                    log.write(chunk)
                    pending.extend(chunk)
                    for line, is_progress in _take_terminal_records(pending):
                        text = _clean_terminal_text(line)
                        if is_progress:
                            latest_progress = text
                        elif text:
                            print(text, flush=True)
                            latest_progress = ""
            now = time.monotonic()
            if (
                latest_progress
                and latest_progress != last_printed_progress
                and now - last_progress_print >= 5
            ):
                print(latest_progress, flush=True)
                last_printed_progress = latest_progress
                last_progress_print = now
            if now - last_activity >= 60 and now - last_heartbeat >= 60:
                print("[runner] process masih berjalan; belum ada output baru selama 60 detik", flush=True)
                last_heartbeat = now
            if process.poll() is not None and not ready:
                break
        if pending:
            text = _clean_terminal_text(bytes(pending))
            if text:
                print(text, flush=True)
        if latest_progress:
            print(latest_progress, flush=True)
    os.close(master_fd)
    return int(process.wait())


def run_with_pipe(command: list[str], cwd: Path, environment: dict[str, str], log_path: Path) -> int:
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        process = subprocess.Popen(
            command, cwd=cwd, env=environment, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        return int(process.wait())


def main() -> int:
    args = parse_args()
    if not args.config.is_file():
        raise FileNotFoundError(f"Config does not exist: {args.config}")
    if not args.dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {args.dataset_dir}")
    config = load_config(args.config)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    run_dir = (
        args.output_root / f"frac{int(args.fraction * 100):03d}" / args.mode
        / f"seed{config['training']['seed']}"
    )
    log_path = args.log_dir / f"frac{int(args.fraction * 100):03d}_{args.mode}_seed{config['training']['seed']}.log"
    command = build_command(args, config)
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    environment["PYTHONIOENCODING"] = "utf-8"
    environment["OMP_NUM_THREADS"] = str(config["distributed"]["omp_threads"])
    environment.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    environment.setdefault("TERM", "xterm-256color")
    print(f"[runner] mode={args.mode} fraction={args.fraction:.0%} seed={config['training']['seed']}", flush=True)
    print(f"[runner] output={run_dir}", flush=True)
    print(f"[runner] log={log_path}", flush=True)
    print(f"[runner] processes={config['distributed']['processes']}", flush=True)
    status = run_with_pty(command, PIPELINE_ROOT, environment, log_path)
    print(f"[runner] torchrun exit code={status}", flush=True)
    return status


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"[runner] ERROR: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2) from exc
