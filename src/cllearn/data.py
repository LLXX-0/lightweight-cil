"""Dataset construction and class-incremental task splits.

The official train/test splits are kept untouched.  For class-incremental
learning we only group the official training samples by class into tasks; the
official test set is grouped in the same way and is never used for training or
hyper-parameter selection.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    num_classes: int
    mean: tuple[float, ...]
    std: tuple[float, ...]
    is_color: bool


DATASET_SPECS: dict[str, DatasetSpec] = {
    "mnist": DatasetSpec("mnist", 10, (0.1307,), (0.3081,), False),
    "fashion_mnist": DatasetSpec(
        "fashion_mnist", 10, (0.2860,), (0.3530,), False
    ),
    "cifar10": DatasetSpec(
        "cifar10",
        10,
        (0.4914, 0.4822, 0.4465),
        (0.2023, 0.1994, 0.2010),
        True,
    ),
    "cifar100": DatasetSpec(
        "cifar100",
        100,
        (0.5071, 0.4865, 0.4409),
        (0.2673, 0.2564, 0.2762),
        True,
    ),
}

_DATASET_CLASSES = {
    "mnist": datasets.MNIST,
    "fashion_mnist": datasets.FashionMNIST,
    "cifar10": datasets.CIFAR10,
    "cifar100": datasets.CIFAR100,
}


def _targets_array(dataset: Dataset) -> np.ndarray:
    targets = getattr(dataset, "targets")
    if torch.is_tensor(targets):
        targets = targets.cpu().numpy()
    return np.asarray(targets, dtype=np.int64)


class LabelledSubset(Dataset):
    """A subset that keeps the original targets aligned with the indices."""

    def __init__(self, dataset: Dataset, indices: Sequence[int]) -> None:
        self.dataset = dataset
        self.indices = np.asarray(indices, dtype=np.int64)
        self.targets = _targets_array(dataset)[self.indices]

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, index: int):
        image, label = self.dataset[int(self.indices[index])]
        return image, int(label)


@dataclass(frozen=True)
class TaskData:
    task_id: int
    name: str
    classes: tuple[int, ...]
    train: LabelledSubset
    val: LabelledSubset
    test: LabelledSubset


def get_task_groups(dataset_name: str) -> list[list[int]]:
    """Return the default class groups for a benchmark."""
    if dataset_name == "cifar100":
        return [list(range(i * 10, (i + 1) * 10)) for i in range(10)]
    if dataset_name in ("mnist", "fashion_mnist", "cifar10"):
        return [list(range(i * 2, i * 2 + 2)) for i in range(5)]
    raise ValueError(f"Unknown dataset: {dataset_name}")


def build_transforms(dataset_name: str, train: bool) -> transforms.Compose:
    spec = DATASET_SPECS[dataset_name]
    ops: list = []
    if train and spec.is_color:
        ops.extend(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
            ]
        )
    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(spec.mean, spec.std),
        ]
    )
    return transforms.Compose(ops)


def stratified_split(
    labels: Sequence[int] | np.ndarray,
    val_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Split relative indices into class-balanced train/val parts."""
    labels = np.asarray(labels, dtype=np.int64)
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in [0, 1), got {val_ratio}")
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("labels must be a non-empty 1-D array")

    rng = np.random.default_rng(seed)
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []

    for label in np.unique(labels):
        index = np.flatnonzero(labels == label)
        rng.shuffle(index)
        n_val = int(round(len(index) * val_ratio))
        if val_ratio > 0.0:
            n_val = max(1, min(n_val, len(index) - 1))
        val_parts.append(index[:n_val])
        train_parts.append(index[n_val:])

    train_idx = np.sort(np.concatenate(train_parts))
    val_idx = np.sort(np.concatenate(val_parts))
    return train_idx, val_idx


def _make_dataset(
    dataset_name: str,
    root: str,
    train: bool,
    transform,
) -> Dataset:
    dataset_cls = _DATASET_CLASSES[dataset_name]
    return dataset_cls(root=root, train=train, download=True, transform=transform)


def build_tasks(
    dataset_name: str,
    root: str = "data",
    val_ratio: float = 0.1,
    seed: int = 42,
    task_groups: Iterable[Iterable[int]] | None = None,
) -> list[TaskData]:
    """Build sequential class-incremental tasks.

    Returns one ``TaskData`` per task.  ``train`` uses training-time
    augmentation; ``val`` and ``test`` use deterministic transforms.
    """
    if dataset_name not in DATASET_SPECS:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    groups = (
        [list(group) for group in task_groups]
        if task_groups is not None
        else get_task_groups(dataset_name)
    )

    train_base = _make_dataset(
        dataset_name, root, True, build_transforms(dataset_name, train=True)
    )
    val_base = _make_dataset(
        dataset_name, root, True, build_transforms(dataset_name, train=False)
    )
    test_base = _make_dataset(
        dataset_name, root, False, build_transforms(dataset_name, train=False)
    )

    train_targets = _targets_array(train_base)
    test_targets = _targets_array(test_base)

    tasks: list[TaskData] = []
    for task_id, classes in enumerate(groups):
        classes = [int(c) for c in classes]
        task_train_indices = np.flatnonzero(np.isin(train_targets, classes))
        if task_train_indices.size == 0:
            raise ValueError(f"Task {task_id} has no training samples: {classes}")

        rel_train, rel_val = stratified_split(
            train_targets[task_train_indices], val_ratio, seed + task_id
        )
        train_indices = task_train_indices[rel_train]
        val_indices = task_train_indices[rel_val]
        test_indices = np.flatnonzero(np.isin(test_targets, classes))

        tasks.append(
            TaskData(
                task_id=task_id,
                name=f"{dataset_name}_task{task_id}",
                classes=tuple(classes),
                train=LabelledSubset(train_base, train_indices),
                val=LabelledSubset(val_base, val_indices),
                test=LabelledSubset(test_base, test_indices),
            )
        )
    return tasks


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build CIL task splits")
    parser.add_argument("--dataset", choices=sorted(DATASET_SPECS), default="mnist")
    parser.add_argument("--root", default="data")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    tasks = build_tasks(
        args.dataset, root=args.root, val_ratio=args.val_ratio, seed=args.seed
    )
    print(f"dataset={args.dataset} tasks={len(tasks)} val_ratio={args.val_ratio}")
    for task in tasks:
        print(
            f"task {task.task_id}: classes={list(task.classes)} "
            f"train={len(task.train)} val={len(task.val)} test={len(task.test)}"
        )


if __name__ == "__main__":
    main()
