from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# COCO 骨架关节连接关系
EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (0, 5), (0, 6), (5, 6),
    (5, 7), (7, 9),
    (6, 8), (8, 10),
    (5, 11), (6, 12),
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16)
]


def build_adjacency():
    A = torch.eye(17)

    for i, j in EDGES:
        A[i, j] = 1
        A[j, i] = 1

    D = torch.diag(A.sum(dim=1).pow(-0.5))

    return D @ A @ D


# Graph Convolution
class GCNLayer(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.linear = nn.Linear(
            in_channels, out_channels
        )

    def forward(self, x, A):

        x = torch.einsum(
            "ij,btjc->btic", A, x
        )

        return F.relu(self.linear(x))


# Causal Temporal Convolution
class CausalConv(nn.Module):

    def __init__(self, in_channels, out_channels, dilation):
        super().__init__()

        self.padding = 2 * dilation

        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=3,
            dilation=dilation
        )

    def forward(self, x):
        x = F.pad(x, (self.padding, 0))
        return F.relu(self.conv(x))


# 完整行为识别模型
class GCN_TCN(nn.Module):

    def __init__(self, num_classes=3):
        super().__init__()

        self.register_buffer(
            "A", build_adjacency()
        )

        self.gcn1 = GCNLayer(4, 32)
        self.gcn2 = GCNLayer(32, 64)

        self.tcn = nn.Sequential(
            CausalConv(68, 64, 1),
            CausalConv(64, 64, 2),
            CausalConv(64, 64, 4),
            CausalConv(64, 64, 8),
            CausalConv(64, 64, 16)
        )

        self.classifier = nn.Linear(
            64, num_classes
        )

    def forward(self, x, motion):

        mask = x[..., 3:4]

        x = self.gcn1(x * mask, self.A) * mask
        x = self.gcn2(x, self.A) * mask

        # 有效关节池化
        x = x.sum(dim=2) / mask.sum(dim=2).clamp(min=1)

        # 融合整体运动特征
        x = torch.cat([x, motion], dim=-1)

        x = x.transpose(1, 2)

        x = self.tcn(x)

        return self.classifier(x[:, :, -1])


if __name__ == "__main__":

    ROOT = Path(__file__).resolve().parent

    data = np.load(
        ROOT / "results/preprocessing/skeleton_dataset.npz"
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    X = torch.tensor(data["X"][:8]).to(device)
    M = torch.tensor(data["motion"][:8]).to(device)

    model = GCN_TCN().to(device)
    model.eval()

    with torch.no_grad():
        output = model(X, M)

    print("Device:", device)
    print("Skeleton input:", X.shape)
    print("Motion input:", M.shape)
    print("Model output:", output.shape)

    print("Model parameters:",
          sum(p.numel() for p in model.parameters()))

    print("GCN-TCN forward test completed.")