import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class ClassificationGECLLoss(nn.Module):
    """
    Pair-loss-only GECL for current batch.

    h1: [B, D]  encoder-1 output
    h2: [B, D]  encoder-2 output

    No memory.
    No previous batch nodes.
    No validation use.
    """

    def __init__(
        self,
        in_channels=128,
        gcn_hidden=128,
        out_channels=64,
        normalize_output=True,
    ):
        super().__init__()

        # For pair-loss-only, keep self-loops OFF.
        self.gcn1 = GCNConv(
            in_channels,
            gcn_hidden,
            add_self_loops=False
        )

        self.gcn2 = GCNConv(
            gcn_hidden,
            out_channels,
            add_self_loops=False
        )

        self.normalize_output = normalize_output

    def _build_adjacency(self, total_node, device):
        """
        Nodes:
            0 ... B-1       = h1 nodes
            B ... 2B-1      = h2 nodes

        Edges:
            h1[i] <-> h2[i]
        """

        if total_node % 2 != 0:
            raise ValueError("total_node must be even because we stack h1 and h2.")

        half = total_node // 2

        row = torch.arange(total_node, device=device).view(-1, 1)
        col = torch.arange(total_node, device=device).view(1, -1)

        # Pair edges only
        mask = (row - col).abs() == half

        edge_index = mask.nonzero(as_tuple=False).t().contiguous()

        return edge_index

    def forward(self, h1, h2):
        if h1 is None or h2 is None:
            raise ValueError("h1 and h2 cannot be None.")

        if h1.dim() != 2 or h2.dim() != 2:
            raise ValueError("h1 and h2 must be 2D tensors with shape [B, D].")

        if h1.shape != h2.shape:
            raise ValueError(
                f"h1 and h2 must have same shape. Got {h1.shape} and {h2.shape}."
            )

        if h1.size(0) == 0:
            return h1.new_tensor(0.0, requires_grad=True)

        B = h1.size(0)

        # Stack current batch only
        x = torch.cat([h1, h2], dim=0)  # [2B, D]

        edge_index = self._build_adjacency(
            total_node=x.size(0),
            device=x.device
        )

        # Two-layer GCN
        h = self.gcn1(x, edge_index)
        h = F.relu(h)

        z = self.gcn2(h, edge_index)

        if self.normalize_output:
            z = F.normalize(z, p=2, dim=1)

        # Split back
        z1 = z[:B]
        z2 = z[B:]

        # Pair alignment loss
        pair_loss = ((z1 - z2) ** 2).sum(dim=1).mean()

        return pair_loss