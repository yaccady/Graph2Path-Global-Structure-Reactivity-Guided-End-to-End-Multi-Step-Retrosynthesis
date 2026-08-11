import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax
import torch.nn.functional as F
from torch_geometric.nn.inits import glorot, zeros

from ..utils.g2e_mol_features import (
    ATOM_SYMBOL_LIST, DEGREES, FORMAL_CHARGE, VALENCE, NUM_Hs,
    CHIRALTAG, HYBRIDIZATION, ATOM_MAP_NUMS, RXN_CLASSES
)

class ChemicalBiasGATLayer(MessagePassing):
    """
    Graph Attention Layer with a chemical bias injected into the attention mechanism.
    Corrected for Multi-Head dimensions and Directional Attention.
    """
    def __init__(self, in_channels: int, out_channels: int, heads: int = 1, edge_dim_cont: int = 1, dropout: float = 0.1):
        # node_dim=0 means we aggregate over neighbors (source nodes)
        super().__init__(aggr='add', node_dim=0)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.dropout = dropout

        # 1. Linear Projection for Node Features
        self.lin = nn.Linear(in_channels, heads * out_channels, bias=False)

        # 2. Attention Vectors (Split into Source and Target for directionality)
        # This allows e_ij != e_ji (Asymmetric Attention)
        self.att_src = nn.Parameter(torch.Tensor(1, heads, out_channels))
        self.att_dst = nn.Parameter(torch.Tensor(1, heads, out_channels))
        
        # 3. Bias (Optional but recommended for GAT)
        self.bias = nn.Parameter(torch.Tensor(heads * out_channels))

        # Optional bias from non-constant continuous edge features. The
        # paper-aligned profile disables this branch because the available BDE
        # channel is constant in the evaluated data path.
        self.chemical_bias_mlp = None
        if edge_dim_cont > 0:
            self.chemical_bias_mlp = nn.Sequential(
                nn.Linear(edge_dim_cont, 16),
                nn.ReLU(),
                nn.Linear(16, heads),
            )
        
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.reset_parameters()

    def reset_parameters(self):
        glorot(self.lin.weight)
        glorot(self.att_src)
        glorot(self.att_dst)
        zeros(self.bias)
        # Init MLP weights using Xavier
        if self.chemical_bias_mlp is not None:
            for layer in self.chemical_bias_mlp:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        zeros(layer.bias)

    def forward(self, x, edge_index, edge_attr_cont):
        H, C = self.heads, self.out_channels

        # Project node features: [N, in] -> [N, H * C]
        x_feat = self.lin(x).view(-1, H, C)
        
        # Calculate 'static' attention parts for src and dst nodes
        # [N, H, C] * [1, H, C] -> sum(-1) -> [N, H]
        alpha_src = (x_feat * self.att_src).sum(dim=-1)
        alpha_dst = (x_feat * self.att_dst).sum(dim=-1)

        # Propagate
        # We pass x_feat so the aggregator receives the projected features
        out = self.propagate(edge_index, x=x_feat, alpha=(alpha_src, alpha_dst), edge_attr_cont=edge_attr_cont)
        
        # Concatenate heads: [N, H, C] -> [N, H * C]
        out = out.view(-1, H * C)
        
        # Add bias
        out = out + self.bias
        return out

    def message(self, x_j, alpha_j, alpha_i, edge_attr_cont, index, ptr, size_i):
        # x_j: [E, H, C] (Source node features)
        # alpha_j: [E, H] (Source node attention part)
        # alpha_i: [E, H] (Target node attention part)
        # edge_attr_cont: [E, edge_dim]
        
        # 1. Calculate semantic attention logits (Standard GAT logic)
        semantic_logits = alpha_i + alpha_j
        
        # 2. Add a continuous-feature bias only when a non-constant channel is
        # explicitly enabled. Otherwise this is a standard graph-attention logit.
        if self.chemical_bias_mlp is None or edge_attr_cont is None:
            chemical_bias = torch.zeros_like(semantic_logits)
        else:
            chemical_bias = self.chemical_bias_mlp(edge_attr_cont)
        
        # 3. Inject bias into logits
        # This is where Physics meets Deep Learning
        final_logits = semantic_logits + chemical_bias
        
        # 4. Normalization
        alpha = self.leaky_relu(final_logits)
        alpha = softmax(alpha, index, ptr, size_i)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        
        # 5. Weighted Sum
        # [E, H, C] * [E, H, 1]
        return x_j * alpha.unsqueeze(-1)


class ChemicalGATEncoder(nn.Module):
    """
    A Graph Encoder that uses the ChemicalBiasGATLayer.
    """
    def __init__(self, hidden_size: int, depth: int, heads: int, atom_cont_dim: int, edge_cont_dim: int, dropout: float = 0.25):
        super().__init__()
        
        # Reuse feature embedding layers from G2E_MPNEncoder
        self.embed_symbol = nn.Embedding(len(ATOM_SYMBOL_LIST), 32)
        self.embed_degree = nn.Embedding(len(DEGREES), 8)
        self.embed_charge = nn.Embedding(len(FORMAL_CHARGE), 4)
        self.embed_hybrid = nn.Embedding(len(HYBRIDIZATION), 8)
        self.embed_valence = nn.Embedding(len(VALENCE), 8)
        self.embed_num_hs = nn.Embedding(len(NUM_Hs), 8)
        self.embed_chiral = nn.Embedding(len(CHIRALTAG), 4)
        self.embed_map_num = nn.Embedding(len(ATOM_MAP_NUMS), 16)
        self.embed_rxn_class = nn.Embedding(len(RXN_CLASSES) + 1, 8)
        
        self.embedding_dim = 32 + 8 + 4 + 8 + 8 + 8 + 4 + 1 + 16 + 8 # Total: 97

        self.input_proj = nn.Linear(self.embedding_dim + atom_cont_dim, hidden_size)

        self.gat_layers = nn.ModuleList()
        
        # Check divisibility to avoid shape errors
        assert hidden_size % heads == 0, f"hidden_size ({hidden_size}) must be divisible by heads ({heads})"
        
        head_dim = hidden_size // heads # Fix for Dimension Mismatch

        for _ in range(depth):
            layer = ChemicalBiasGATLayer(
                in_channels=hidden_size,
                out_channels=head_dim, # Output of each head is smaller
                heads=heads,           # Total output = heads * head_dim = hidden_size
                edge_dim_cont=edge_cont_dim,
                dropout=dropout
            )
            self.gat_layers.append(layer)

        # Output projection (optional, but good for stability)
        self.output_proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, x_cat, edge_index, edge_attr_cat, x_cont, edge_attr_cont):
        # 1. Embed categorical features
        symbol_idx, degree_idx, charge_idx, hybrid_idx, valence_idx, num_hs_idx, chiral_idx = \
            x_cat[:, 0], x_cat[:, 1], x_cat[:, 2], x_cat[:, 3], x_cat[:, 4], x_cat[:, 5], x_cat[:, 6]
        
        # Handle cases where input might not have all columns (e.g. inference)
        is_aromatic = x_cat[:, 7].unsqueeze(1).float()
        map_num_idx = x_cat[:, 8]
        
        if x_cat.shape[1] > 9:
            rxn_class_idx = x_cat[:, 9]
        else:
            # Fallback for inference if rxn class is missing
            rxn_class_idx = torch.full_like(symbol_idx, fill_value=len(RXN_CLASSES))

        h_cat = torch.cat([
            self.embed_symbol(symbol_idx), self.embed_degree(degree_idx), self.embed_charge(charge_idx),
            self.embed_hybrid(hybrid_idx), self.embed_valence(valence_idx), self.embed_num_hs(num_hs_idx),
            self.embed_chiral(chiral_idx), is_aromatic, self.embed_map_num(map_num_idx),
            self.embed_rxn_class(rxn_class_idx)
        ], dim=1)
        
        # 2. Concatenate with continuous features and project
        if x_cont is not None:
             h_initial = torch.cat([h_cat, x_cont], dim=1)
        else:
             h_initial = h_cat # Handle case where atom cont features are not used

        h = self.input_proj(h_initial)
        h = F.relu(h)
        
        # 3. GAT layers loop
        for layer in self.gat_layers:
            # Skip connection is very important for Deep GNNs!
            h_in = h
            h = layer(h, edge_index, edge_attr_cont)
            h = F.elu(h) # GAT papers often use ELU
            h = h + h_in # Residual Connection
            
        # 4. Final output projection
        out = self.output_proj(h)
        return out
