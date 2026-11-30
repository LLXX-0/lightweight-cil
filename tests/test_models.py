import torch

from cllearn.models import SmallCNN, count_parameters, resnet18_cifar


def test_smallcnn_output_shape():
    model = SmallCNN(num_classes=10)
    output = model(torch.randn(2, 1, 28, 28))
    assert output.shape == (2, 10)
    assert count_parameters(model) > 0


def test_resnet18_cifar_output_shape():
    model = resnet18_cifar(num_classes=10)
    output = model(torch.randn(2, 3, 32, 32))
    assert output.shape == (2, 10)
