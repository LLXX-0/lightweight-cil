import numpy as np
import torch

from cllearn.buffer import ReplayBuffer


class FakeDataset:
    def __init__(self, samples_per_class=10, num_classes=2):
        self.data = []
        self.targets = []
        for class_id in range(num_classes):
            for _ in range(samples_per_class):
                self.data.append(torch.zeros(1, 4, 4))
                self.targets.append(class_id)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index], self.targets[index]


def test_buffer_is_class_balanced_and_respects_capacity():
    dataset = FakeDataset(samples_per_class=10, num_classes=2)
    buffer = ReplayBuffer(capacity=10, seed=0)
    buffer.add_task(dataset, classes=[0, 1], per_class=5)
    assert len(buffer) == 10
    counts = buffer.class_counts()
    assert counts.tolist() == [5, 5]

    images, labels = buffer.sample(batch_size=4)
    assert images.shape == (4, 1, 4, 4)
    assert labels.shape == (4,)


def test_empty_buffer_raises():
    buffer = ReplayBuffer(capacity=10, seed=0)
    try:
        buffer.sample(4)
    except ValueError:
        return
    raise AssertionError("Expected ValueError for empty buffer")
