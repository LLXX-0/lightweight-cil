import numpy as np
import torch

from cllearn.data import LabelledSubset, get_task_groups, stratified_split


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


def test_task_groups():
    assert get_task_groups("mnist") == [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]
    assert len(get_task_groups("cifar100")) == 10
    assert len(get_task_groups("cifar100")[0]) == 10


def test_stratified_split_is_class_balanced_and_disjoint():
    labels = np.repeat(np.arange(10), 10)
    train_idx, val_idx = stratified_split(labels, val_ratio=0.1, seed=0)
    assert len(val_idx) == 10
    assert np.array_equal(np.sort(val_idx), val_idx)
    assert len(set(train_idx.tolist()) & set(val_idx.tolist())) == 0
    for class_id in range(10):
        assert np.sum(labels[val_idx] == class_id) == 1


def test_labelled_subset_keeps_targets():
    dataset = FakeDataset(samples_per_class=10, num_classes=2)
    subset = LabelledSubset(dataset, [0, 10, 15])
    assert subset.targets.tolist() == [0, 1, 1]
    _, label = subset[1]
    assert label == 1
