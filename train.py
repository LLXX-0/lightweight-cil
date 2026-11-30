"""Train a class-incremental learning baseline.

Example:
    python train.py --config configs/split_mnist_finetune.yaml
    python train.py --config configs/split_mnist_er.yaml --epochs 1 --max-tasks 2
"""
from __future__ import annotations

import argparse
import logging
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cllearn.buffer import ReplayBuffer  # noqa: E402
from cllearn.data import DATASET_SPECS, build_tasks  # noqa: E402
from cllearn.metrics import compute_metrics, fill_accuracy_matrix  # noqa: E402
from cllearn.models import build_model, count_parameters  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a CIL baseline")
    parser.add_argument("--config", required=True, help="Path to a YAML config")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-tasks", dest="max_tasks", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--method", default=None)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--buffer-size", dest="buffer_size", type=int, default=None)
    parser.add_argument(
        "--buffer-per-class", dest="buffer_per_class", type=int, default=None
    )
    parser.add_argument("--results-dir", dest="results_dir", default=None)
    parser.add_argument("--logs-dir", dest="logs_dir", default=None)
    return parser.parse_args()


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return config


def apply_overrides(config: dict, args: argparse.Namespace) -> dict:
    for key in (
        "epochs",
        "max_tasks",
        "device",
        "method",
        "dataset",
        "seed",
        "buffer_size",
        "buffer_per_class",
        "results_dir",
        "logs_dir",
    ):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    return config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    return torch.device(name)


def setup_logger(log_file: Path, run_name: str) -> logging.Logger:
    logger = logging.getLogger(f"cllearn.{run_name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        predictions = model(images).argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.numel()
    return correct / total if total else 0.0


def train_one_task(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    method: str,
    buffer: ReplayBuffer | None,
    batch_size: int,
    epochs: int,
    task_id: int,
    logger: logging.Logger,
) -> float:
    model.train()
    last_loss = 0.0
    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        seen = 0
        start = time.perf_counter()
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)

            if method == "er" and buffer is not None and len(buffer) > 0:
                replay_images, replay_labels = buffer.sample(batch_size)
                replay_images = replay_images.to(device, non_blocking=True)
                replay_labels = replay_labels.to(device, non_blocking=True)
                loss = loss + criterion(model(replay_images), replay_labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            seen += labels.size(0)

        last_loss = running_loss / max(seen, 1)
        logger.info(
            "task=%d epoch=%d/%d loss=%.4f time=%.1fs",
            task_id,
            epoch,
            epochs,
            last_loss,
            time.perf_counter() - start,
        )
    return last_loss


def main() -> None:
    args = parse_args()
    config = apply_overrides(load_config(args.config), args)

    dataset = str(config["dataset"])
    if dataset not in DATASET_SPECS:
        raise ValueError(f"Unknown dataset: {dataset}")
    spec = DATASET_SPECS[dataset]

    method = str(config.get("method", "finetune")).lower()
    if method not in {"finetune", "er"}:
        raise NotImplementedError(
            f"Method {method!r} is not implemented yet (finetune, er)"
        )

    model_name = str(config.get("model") or ("resnet18" if spec.is_color else "smallcnn"))
    epochs = int(config.get("epochs", 5))
    batch_size = int(config.get("batch_size", 64))
    seed = int(config.get("seed", 42))
    max_tasks = config.get("max_tasks")
    device = resolve_device(str(config.get("device", "auto")))

    results_dir = Path(config.get("results_dir", "results"))
    logs_dir = Path(config.get("logs_dir", "logs"))
    checkpoints_dir = Path("checkpoints")
    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    run_name = f"{dataset}_{method}_{model_name}_seed{seed}"
    if max_tasks is not None:
        run_name += f"_t{int(max_tasks)}"
    logger = setup_logger(logs_dir / f"{run_name}.log", run_name)

    set_seed(seed)
    logger.info("run=%s device=%s", run_name, device)
    logger.info("config=%s", config)

    tasks = build_tasks(
        dataset,
        root=str(config.get("data_root", "data")),
        val_ratio=float(config.get("val_ratio", 0.1)),
        seed=seed,
    )
    if max_tasks is not None:
        max_tasks = int(max_tasks)
        if max_tasks < 1:
            raise ValueError("max_tasks must be >= 1")
        tasks = tasks[:max_tasks]

    in_channels = 3 if spec.is_color else 1
    model = build_model(model_name, num_classes=spec.num_classes, in_channels=in_channels)
    model.to(device)
    logger.info("model=%s params=%d", model_name, count_parameters(model))

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=float(config.get("lr", 0.01)),
        momentum=float(config.get("momentum", 0.9)),
        weight_decay=float(config.get("weight_decay", 0.0005)),
    )
    criterion = nn.CrossEntropyLoss()

    buffer = None
    if method == "er":
        buffer_size = int(config.get("buffer_size", 500))
        per_class = int(config.get("buffer_per_class", 50))
        logger.info(
            "buffer capacity=%d per_class=%d", buffer_size, per_class
        )
        buffer = ReplayBuffer(capacity=buffer_size, seed=seed)

    accuracy_rows: list[list[float]] = []
    for task in tasks:
        logger.info(
            "task=%d classes=%s train=%d val=%d test=%d",
            task.task_id,
            list(task.classes),
            len(task.train),
            len(task.val),
            len(task.test),
        )
        train_loader = DataLoader(
            task.train,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=device.type == "cuda",
        )
        train_one_task(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            method,
            buffer,
            batch_size,
            epochs,
            task.task_id,
            logger,
        )

        if method == "er" and buffer is not None:
            buffer.add_task(
                task.train,
                classes=task.classes,
                per_class=int(config.get("buffer_per_class", 50)),
            )
            logger.info("buffer size after task %d: %d", task.task_id, len(buffer))

        row: list[float] = []
        for seen_task in tasks[: task.task_id + 1]:
            test_loader = DataLoader(
                seen_task.test,
                batch_size=256,
                shuffle=False,
                num_workers=0,
                pin_memory=device.type == "cuda",
            )
            accuracy = evaluate(model, test_loader, device)
            row.append(accuracy)
            logger.info(
                "eval after task %d on task %d: %.4f",
                task.task_id,
                seen_task.task_id,
                accuracy,
            )
        accuracy_rows.append(row)

    matrix = fill_accuracy_matrix(accuracy_rows, num_tasks=len(tasks))
    metrics = compute_metrics(matrix)
    logger.info(
        "ACC=%.4f BWT=%.4f Forgetting=%.4f",
        metrics["ACC"],
        metrics["BWT"],
        metrics["Forgetting"],
    )

    pd.DataFrame(matrix).to_csv(results_dir / f"{run_name}_acc_matrix.csv", index=False)
    pd.DataFrame([metrics]).to_csv(results_dir / f"{run_name}_metrics.csv", index=False)
    with open(results_dir / f"{run_name}_config.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, allow_unicode=True, sort_keys=True)

    torch.save(
        {
            "model": model.state_dict(),
            "config": config,
            "acc_matrix": matrix,
            "metrics": metrics,
        },
        checkpoints_dir / f"{run_name}.pt",
    )
    logger.info("saved results to %s and checkpoint to %s", results_dir, checkpoints_dir)


if __name__ == "__main__":
    main()
