"""Parameter-matched, unidirectional LSTM control for the SAFER reference model."""
import torch
from torch import nn
from baseline_model import GCNLayer, build_adjacency


class GraphLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("A", build_adjacency())
        self.gcn1 = GCNLayer(4, 32)
        self.gcn2 = GCNLayer(32, 64)
        self.lstm = nn.LSTM(68, 95, batch_first=True)
        self.classifier = nn.Linear(95, 3)

    def forward(self, x, motion):
        mask = x[..., 3:4]
        x = self.gcn1(x * mask, self.A) * mask
        x = self.gcn2(x, self.A) * mask
        pooled = x.sum(2) / mask.sum(2).clamp(min=1)
        features = torch.cat((pooled, motion[..., :4]), dim=-1)
        sequence, _ = self.lstm(features)
        return self.classifier(sequence[:, -1])
