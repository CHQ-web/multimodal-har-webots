"""Skeleton graph with visible-neighbour aggregation and temporal observation masks."""
import torch

from baseline_model import CausalConv, GCN_TCN


class MaskedGCNTCN(GCN_TCN):
    """x[B,T,17,4] has a joint flag; motion[B,T,5] ends with observed-box flag."""

    def __init__(self):
        super().__init__(num_classes=3)
        self.tcn[0] = CausalConv(64 + 17 + 5, 64, 1)

    def forward(self, x, motion):
        visible = x[..., 3:4] > .5
        features = torch.where(visible, x, 0.)
        mask = visible.to(x.dtype)
        support = torch.einsum('ij,btjc->btic', self.A, mask)
        for layer in (self.gcn1, self.gcn2):
            pooled = torch.einsum('ij,btjc->btic', self.A, features) / support.clamp_min(1e-6)
            features = torch.relu(layer.linear(pooled)) * mask
        pooled = features.sum(dim=2) / mask.sum(dim=2).clamp_min(1.)
        temporal = torch.cat((pooled, mask.squeeze(-1), motion), dim=-1)
        return self.classifier(self.tcn(temporal.transpose(1, 2))[:, :, -1])


class ReferenceGCNTCN(GCN_TCN):
    """Original graph / temporal model on exactly the same windows and first four motion channels."""

    def forward(self, x, motion):
        return super().forward(x, motion[..., :4])
