"""Model architectures for CIFAR-10 classification."""

from .lenet import LeNetBuilder
from .resnet import ResNetBuilder

__all__ = ['LeNetBuilder', 'ResNetBuilder']
