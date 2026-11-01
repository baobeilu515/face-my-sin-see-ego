"""A small MLP whose weight matrices and forward pass are built explicitly."""

from __future__ import annotations

import torch
from torch import nn


class ManualMLP(nn.Module):
    """784 -> 256 -> 128 -> 10 MLP; no pretrained or ready-made classifier."""

    def __init__(self) -> None:
        super().__init__()
        self.weight1 = nn.Parameter(torch.empty(784, 256))
        self.bias1 = nn.Parameter(torch.zeros(256))
        self.weight2 = nn.Parameter(torch.empty(256, 128))
        self.bias2 = nn.Parameter(torch.zeros(128))
        self.weight3 = nn.Parameter(torch.empty(128, 10))
        self.bias3 = nn.Parameter(torch.zeros(10))

        nn.init.kaiming_uniform_(self.weight1, nonlinearity="relu")
        nn.init.kaiming_uniform_(self.weight2, nonlinearity="relu")
        nn.init.xavier_uniform_(self.weight3)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        values = images.reshape(images.shape[0], 784)
        hidden1 = torch.relu(values @ self.weight1 + self.bias1)
        hidden2 = torch.relu(hidden1 @ self.weight2 + self.bias2)
        return hidden2 @ self.weight3 + self.bias3
