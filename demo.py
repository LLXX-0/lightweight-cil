"""Automated demo driver for screen recording.

It types each command as if a person were entering it, executes it for real,
and pauses at the points where the recording should linger on a result.

Usage (inside the project virtual environment):
    python demo.py                 # full demo, ~6 minutes
    python demo.py --fast          # short rehearsal, ~3 minutes
    python demo.py --no-type       # skip the typing animation
    python demo.py --clean         # delete previous seed42 results first

All console output is ASCII on purpose: the project path contains Chinese
characters and Windows terminals can mangle them while recording.  Nothing is
faked -- every command below is actually executed.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
PY = "python"
VENV_BIN = str(Path(sys.executable).parent)
LINE = "=" * 74

TYPE_SPEED = 0.028
PAUSE_SCALE = 1.0


def banner(step: str, title: str) -> None:
    print()
    print(LINE)
    print(f"  {step}  {title}")
    print(LINE)
    sys.stdout.flush()


def pause(seconds: float, note: str = "") -> None:
    seconds = seconds * PAUSE_SCALE
    print(f"    [holding {seconds:.0f}s]" + (f" {note}" if note else ""))
    sys.stdout.flush()
    time.sleep(seconds)


def type_command(command: str, enabled: bool = True, speed: float | None = None) -> None:
    speed = TYPE_SPEED if speed is None else speed
    print()
    sys.stdout.write("> ")
    sys.stdout.flush()
    if enabled:
        for char in command:
            sys.stdout.write(char)
            sys.stdout.flush()
            time.sleep(speed)
    else:
        sys.stdout.write(command)
        sys.stdout.flush()
    print()
    sys.stdout.flush()


def run(command: str, typing: bool = True, speed: float | None = None) -> int:
    """Type the command, then execute it in the project directory."""
    type_command(command, enabled=typing, speed=speed)
    time.sleep(0.35)
    env = os.environ.copy()
    env["PATH"] = VENV_BIN + os.pathsep + env.get("PATH", "")
    return subprocess.run(command, shell=True, cwd=PROJECT, env=env).returncode


def list_directory(relative: str = ".") -> None:
    """ASCII-only replacement for `dir`, so the recording is readable."""
    target = (PROJECT / relative).resolve()
    print(f"    {relative}/")
    entries = sorted(target.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
    for entry in entries:
        if entry.name in {".venv", "__pycache__", ".pytest_cache", ".git", ".idea"}:
            continue
        if entry.is_dir():
            print(f"    <DIR>  {entry.name}/")
        else:
            print(f"    {entry.stat().st_size:>8d}  {entry.name}")
    print()


def print_file(relative: str) -> None:
    path = PROJECT / relative
    print(f"    --- {relative} ---")
    if not path.exists():
        print("    (missing)")
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        print(f"    {line}")
    print()


def show_file(path: Path, start_marker: str, end_marker: str,
              max_lines: int = 40) -> None:
    """Print a slice of a source file, framed for the camera."""
    if not path.exists():
        print(f"    (missing file: {path.name})")
        return
    lines = path.read_text(encoding="utf-8").splitlines()
    start, end = 0, len(lines)
    for i, line in enumerate(lines):
        if start_marker in line:
            start = max(0, i - 2)
            break
    for i in range(start, len(lines)):
        if end_marker in lines[i] and i > start:
            end = i + 1
            break
    print(f"    src/cllearn/{path.name}")
    print()
    for line in lines[start:end][:max_lines]:
        print(f"    {line}")
    print()


def clean_previous() -> None:
    removed = 0
    for pattern in ("mnist_finetune_smallcnn_seed42*", "mnist_er_smallcnn_seed42*"):
        for path in list((PROJECT / "results").glob(pattern)):
            path.unlink()
            removed += 1
        for path in list((PROJECT / "logs").glob(f"{pattern}.log")):
            path.unlink()
            removed += 1
    checkpoints = PROJECT / "checkpoints"
    if checkpoints.exists():
        shutil.rmtree(checkpoints)
    print(f"    cleaned {removed} previous result/log files")


def check_environment() -> None:
    banner("STEP 1 / 8", "Project structure and environment")
    list_directory(".")
    pause(3, "project layout")
    run("git log --oneline", typing=False)
    pause(3, "commit history")


def check_tests() -> None:
    banner("STEP 2 / 8", "Unit tests")
    run("python -m pytest -q", typing=True)
    pause(4, "expect: 10 passed")


def show_metrics_source() -> None:
    banner("STEP 3 / 8", "Metric implementation (ACC / BWT / Forgetting)")
    show_file(
        PROJECT / "src" / "cllearn" / "metrics.py",
        "def compute_metrics",
        "def fill_accuracy_matrix",
    )
    pause(4, "metric definition")


def run_finetune(fast: bool) -> int:
    banner("STEP 4 / 8", "Fine-tuning on 5 Split-MNIST tasks")
    extra = " --epochs 1" if fast else ""
    code = run(f"python train.py --config configs/split_mnist_finetune.yaml{extra}")
    pause(6, "expect Forgetting ~0.99")
    return code


def run_replay(fast: bool) -> int:
    banner("STEP 5 / 8", "Experience Replay on 5 Split-MNIST tasks")
    extra = " --epochs 1" if fast else ""
    code = run(f"python train.py --config configs/split_mnist_er.yaml{extra}")
    pause(6, "expect Forgetting much lower than fine-tuning")
    return code


def show_results() -> None:
    banner("STEP 6 / 8", "Saved metrics and checkpoints")
    print_file("results/mnist_finetune_smallcnn_seed42_metrics.csv")
    pause(3, "fine-tuning metrics")
    print_file("results/mnist_er_smallcnn_seed42_metrics.csv")
    pause(3, "replay metrics")
    print_file("results/mnist_er_smallcnn_seed42_acc_matrix.csv")
    pause(4, "accuracy matrix")
    list_directory("results")
    pause(3, "result files")
    list_directory("checkpoints")
    pause(4, "saved weights")


def show_git() -> None:
    banner("STEP 7 / 8", "Reproducibility record")
    run("git log --oneline --graph", typing=True)
    pause(5, "commit history")
    run("git remote -v", typing=True)
    pause(3, "remote repository")


def finish(fast: bool) -> None:
    banner("STEP 8 / 8", "Demo complete")
    if fast:
        print("    Rehearsal mode (--fast) used 1 epoch per task;")
        print("    record the real demo without --fast for final numbers.")
    else:
        print("    Expected: fine-tuning ACC ~0.10 / Forgetting ~0.99")
        print("              replay     ACC ~0.72 / Forgetting ~0.35")
    print()
    print("    Stop the screen recording now.")
    print(LINE)
    sys.stdout.flush()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Automated demo for recording")
    parser.add_argument("--fast", action="store_true", help="1 epoch per task")
    parser.add_argument("--no-type", dest="no_type", action="store_true",
                        help="disable the typing animation")
    parser.add_argument("--clean", action="store_true",
                        help="delete previous seed42 results before starting")
    parser.add_argument("--speed", type=float, default=0.028,
                        help="typing speed in seconds per character")
    parser.add_argument("--pause-scale", dest="pause_scale", type=float, default=1.0,
                        help="multiply every hold duration")
    parser.add_argument(
        "--only",
        choices=["setup", "test", "method", "finetune", "replay", "results", "git"],
        help="run a single stage and exit",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    global TYPE_SPEED, PAUSE_SCALE
    TYPE_SPEED = args.speed
    PAUSE_SCALE = args.pause_scale
    started = time.perf_counter()
    print(LINE)
    print("  Lightweight Class-Incremental Learning - automated demo")
    print("  (run from the project root; all commands are executed for real)")
    print(LINE)
    sys.stdout.flush()
    time.sleep(1.0)

    if args.clean:
        print("    cleaning previous seed42 results ...")
        clean_previous()
        time.sleep(1.0)

    only = args.only
    if only is None:
        check_environment()
        check_tests()
        show_metrics_source()
        run_finetune(args.fast)
        run_replay(args.fast)
        show_results()
        show_git()
        finish(args.fast)
    else:
        mapping = {
            "setup": check_environment,
            "test": check_tests,
            "method": show_metrics_source,
            "finetune": lambda: run_finetune(args.fast),
            "replay": lambda: run_replay(args.fast),
            "results": show_results,
            "git": show_git,
        }
        mapping[only]()

    elapsed = time.perf_counter() - started
    print(f"\n    total elapsed: {elapsed / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
