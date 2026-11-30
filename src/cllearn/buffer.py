"""A small class-balanced replay buffer."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset


class ReplayBuffer:
    def __init__(self, capacity: int, seed: int = 42) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self.rng = np.random.default_rng(seed)
        self.images: torch.Tensor | None = None
        self.labels: torch.Tensor | None = None

    def __len__(self) -> int:
        return 0 if self.labels is None else int(self.labels.numel())

    def add_task(
        self,
        dataset: Dataset,
        classes: Sequence[int],
        per_class: int,
    ) -> None:
        """Sample ``per_class`` examples for each class and append them."""
        if per_class <= 0:
            return
        targets = np.asarray(getattr(dataset, "targets"))
        new_images: list[torch.Tensor] = []
        new_labels: list[int] = []

        for class_id in classes:
            class_index = np.flatnonzero(targets == int(class_id))
            if class_index.size == 0:
                continue
            chosen = self.rng.choice(
                class_index, size=min(per_class, class_index.size), replace=False
            )
            for index in chosen:
                image, label = dataset[int(index)]
                new_images.append(image)
                new_labels.append(int(label))

        if not new_images:
            return
        images = torch.stack(new_images).cpu()
        labels = torch.tensor(new_labels, dtype=torch.long)

        if self.images is None:
            self.images = images
            self.labels = labels
        else:
            self.images = torch.cat([self.images, images], dim=0)
            self.labels = torch.cat([self.labels, labels], dim=0)

        if len(self) > self.capacity:
            raise ValueError(
                f"Buffer capacity exceeded: {len(self)} > {self.capacity}. "
                "Reduce per_class or increase capacity."
            )

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        if len(self) == 0:
            raise ValueError("Cannot sample from an empty buffer")
        size = min(int(batch_size), len(self))
        indices = self.rng.choice(len(self), size=size, replace=False)
        return self.images[indices], self.labels[indices]

    def class_counts(self) -> np.ndarray:
        if self.labels is None:
            return np.zeros(0, dtype=np.int64)
        return np.bincount(self.labels.numpy(), minlength=int(self.labels.max()) + 1)
