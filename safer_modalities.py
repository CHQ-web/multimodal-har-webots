"""Paired input ablations. Same parameter layout as the augmented reference C."""
import torch
from masked_gcn_tcn import ReferenceGCNTCN


class SkeletonOnly(ReferenceGCNTCN):
    def forward(self, x, motion):
        return super().forward(x, torch.zeros_like(motion))


class MotionOnly(ReferenceGCNTCN):
    def forward(self, x, motion):
        # An empty pose pools to exactly 64 zeros. Skip the inactive graph.
        empty = motion.new_zeros((*motion.shape[:2], 64))
        features = torch.cat((empty, motion[..., :4]), dim=-1)
        return self.classifier(self.tcn(features.transpose(1, 2))[:, :, -1])


SINGLE = {"skeleton_only": SkeletonOnly, "motion_only": MotionOnly}
