class ClassificationGECLLoss(nn.Module):
    def __init__(
        self,
        in_channels=128,
        gcn_hidden=128,
        out_channels=64,
    ):
        super().__init__()
        self.gcn1=GCNConv(in_channels,gcn_hidden)
        self.gcn2=GCNConv(gcn_hidden,out_channels)
        self.reset_parameters

    def reset_parameters(self):
        self.storage_embed_1=[]
        self.storage_embed_2=[]

    def construct_graph(self,embed1,embed2):
        self.storage_embed_1=[e.detach() for e in self.storage_embed_1]
        self.storage_embed_2=[e.detach() for e in self.storage_embed_2]    

        self.storage_embed_1.append(embed1)
        self.storage_embed_2.append(embed2)

    def destruct_graph(self):
        self.reset_parameters()

    def _build_adjacency(self, total_node):
        """
        mask -> adjacency matrix of shape total_node X total_node.
        mask[i,j]=1 if i=j or abs(i-j)=total_node/2
        create the mask matrix
        """ 
        edge_index = mask.nonzero(as_tuple=False).t().contiguous()
        return edge_index, mask
    
    def forward(self, h1, h2, end_epoch):
        if len(h1)!=len(h2):
            #"error"
        else len(h1)==0:
            return torch.tensor(0.0, requires_grad=True)
        
        construct_graph(h1.h2)
        batch_e1=torch.cat(self.storage_embed_1,dim=0)
        batch_e2=torch.cat(self.storage_embed_2,dim=0)
        x = torch.cat([batch_e1,batch_e2],dim=0)
        total_node = x.shape[0]
        edge_index, mask = self._build_adjacency(batch_size)
        h_reduced1 = self.gcn1(x,edge_index)
        h_reduced2 = self.gcn1(h_reduced1,edge_index)
        h_reduced = F.relu(h_reduced)

        h_dist = torch.cdist(h_reduced, h_reduced, p=2)
        loss_matrix = h_dist*mask
        loss=loss_matrix.mean()

        if end_epoch:
            self.destruct_graph()

        return loss
                



import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class ClassificationGECLLoss(nn.Module):
    def __init__(
        self,
        in_channels=128,
        gcn_hidden=128,
        out_channels=64,
    ):
        super().__init__()

        # Important:
        # We set add_self_loops=False because we manually control the graph edges.
        self.gcn1 = GCNConv(in_channels, gcn_hidden)
        self.gcn2 = GCNConv(gcn_hidden, out_channels)
        self.reset_parameters()


    def _build_adjacency(self, total_node, device):
        if total_node % 2 != 0:
            raise ValueError("total_node must be even because we stack h1 and h2.")

        half = total_node // 2

        row = torch.arange(total_node, device=device).view(-1, 1)
        col = torch.arange(total_node, device=device).view(1, -1)

        # Pair edges: h1[i] <-> h2[i]
        mask = (row - col).abs() == half
        edge_index = mask.nonzero(as_tuple=False).t().contiguous()

        return edge_index, mask

    def forward(self, h1, h2, end_epoch=False, return_details=False):
        if h1 is None or h2 is None:
            raise ValueError("h1 and h2 cannot be None.")

        if h1.dim() != 2 or h2.dim() != 2:
            raise ValueError("h1 and h2 must be 2D tensors with shape [B, D].")

        if h1.shape != h2.shape:
            raise ValueError(f"h1 and h2 must have same shape. Got {h1.shape} and {h2.shape}.")

        if h1.size(0) == 0:
            zero_loss = h1.new_tensor(0.0, requires_grad=True)
            if return_details:
                return zero_loss, {"pair_loss": zero_loss.detach()}
            return zero_loss

        current_batch_size = h1.size(0)

    
        batch_e1 = h1
        batch_e2 = h2

        # Number of samples stored/current
        N = batch_e1.size(0)

        # Stack two modalities as graph nodes
        # x: [2N, D]
        x = torch.cat([batch_e1, batch_e2], dim=0)

        total_node = x.size(0)

        # -------------------------------
        # 3. Build graph
        # -------------------------------
        edge_index, edge_mask = self._build_adjacency(
            total_node=total_node,
            device=x.device
        )

        # -------------------------------
        # 4. Two-layer GCN
        # -------------------------------
        h = self.gcn1(x, edge_index)
        h = F.relu(h)

        z = self.gcn2(h, edge_index)

        if self.normalize_output:
            z = F.normalize(z, p=2, dim=1)

        # Split again
        z1 = z[:N]    # modality/view 1
        z2 = z[N:]    # modality/view 2

    
        z1_loss = z1
        z2_loss = z2

        pair_loss = ((z1_loss - z2_loss) ** 2).sum(dim=1).mean()
        return pair_loss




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