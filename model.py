"""
CAMDA: Contrastive and Meta-path Aware Learning for miRNA-Disease Association Prediction

This module contains the core model components:
- GCN encoders for graph learning
- Attention mechanisms for metapath fusion
- HeteroGraphEncoder for cross-type message passing
- CAMDA main model class
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Graph Encoder Components
# =============================================================================

class GCNLayer(nn.Module):
    """Single GCN layer with symmetric normalization."""

    def __init__(self, in_feats, out_feats):
        super(GCNLayer, self).__init__()
        self.linear = nn.Linear(in_feats, out_feats, bias=False)

    def forward(self, adj, features):
        # Add self-loop
        adj_self_loop = adj + torch.eye(adj.shape[0], device=adj.device)

        # Symmetric normalization: D^{-1/2} A D^{-1/2}
        D = torch.sum(adj_self_loop, 1)
        D_inv_sqrt = torch.pow(D, -0.5)
        D_inv_sqrt[torch.isinf(D_inv_sqrt)] = 0
        D_mat_inv_sqrt = torch.diag(D_inv_sqrt)
        norm_adj = torch.matmul(torch.matmul(D_mat_inv_sqrt, adj_self_loop), D_mat_inv_sqrt)

        # Message passing
        h = torch.matmul(norm_adj, features)
        return self.linear(h)


class GCN(nn.Module):
    """Multi-layer GCN encoder with residual connections."""

    def __init__(self, in_feats, out_feats, num_layers=2, dropout=0.1):
        super(GCN, self).__init__()
        self.layers = nn.ModuleList()
        self.layers.append(GCNLayer(in_feats, out_feats))

        for _ in range(num_layers - 1):
            self.layers.append(GCNLayer(out_feats, out_feats))

        self.dropout = nn.Dropout(dropout)

    def forward(self, adj, features):
        h = features
        for i, layer in enumerate(self.layers):
            h_in = h
            h = layer(adj, h)
            if i < len(self.layers) - 1:
                h = F.relu(h)
                h = self.dropout(h)
            # Residual connection
            if h.shape == h_in.shape:
                h = h + h_in
        return h


# =============================================================================
# Attention Mechanisms
# =============================================================================

class Attention(nn.Module):
    """Standard attention for metapath fusion."""

    def __init__(self, in_size, hidden_size=128):
        super(Attention, self).__init__()
        self.project = nn.Sequential(
            nn.Linear(in_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1, bias=False)
        )

    def forward(self, z):
        # z: (N, M, D) - N nodes, M metapaths, D dimension
        w = self.project(z).mean(0)  # (M, 1)
        beta = torch.softmax(w, dim=0)  # (M, 1)
        beta = beta.expand((z.shape[0],) + beta.shape)  # (N, M, 1)
        return (beta * z).sum(1)  # (N, D)


# =============================================================================
# Heterogeneous Graph Encoder
# =============================================================================

class HeteroGraphEncoder(nn.Module):
    """
    Heterogeneous Graph Encoder for cross-type message passing.

    Encodes the miRNA-disease association matrix to capture
    cross-type structural patterns. This replaces the topology view
    with bidirectional message passing on the bipartite graph.

    Architecture:
        - miRNA receives messages from associated diseases
        - Disease receives messages from associated miRNAs
        - Gated residual updates with attention
    """

    def __init__(self, hid_feats, num_layers=2, dropout=0.1):
        super(HeteroGraphEncoder, self).__init__()
        self.hid_feats = hid_feats
        self.num_layers = num_layers

        # Message passing layers: miRNA -> disease and disease -> miRNA
        self.m2d_layers = nn.ModuleList()
        self.d2m_layers = nn.ModuleList()

        for _ in range(num_layers):
            self.m2d_layers.append(nn.Sequential(
                nn.Linear(hid_feats, hid_feats),
                nn.ReLU(),
                nn.Dropout(dropout)
            ))
            self.d2m_layers.append(nn.Sequential(
                nn.Linear(hid_feats, hid_feats),
                nn.ReLU(),
                nn.Dropout(dropout)
            ))

        # Attention for gated aggregation
        self.attn_m = nn.Sequential(
            nn.Linear(hid_feats * 2, hid_feats),
            nn.Tanh(),
            nn.Linear(hid_feats, 1)
        )
        self.attn_d = nn.Sequential(
            nn.Linear(hid_feats * 2, hid_feats),
            nn.Tanh(),
            nn.Linear(hid_feats, 1)
        )

    def forward(self, A_md, h_m, h_d):
        """
        Forward pass for heterogeneous message passing.

        Args:
            A_md: (M, D) miRNA-disease association matrix (training only)
            h_m: (M, hid_feats) projected miRNA features
            h_d: (D, hid_feats) projected disease features

        Returns:
            m_hetero: (M, hid_feats) heterogeneous miRNA embeddings
            d_hetero: (D, hid_feats) heterogeneous disease embeddings
        """
        # Normalize adjacency for message passing
        A_md_norm = A_md / (A_md.sum(dim=1, keepdim=True) + 1e-8)  # (M, D)
        A_dm_norm = A_md.t() / (A_md.t().sum(dim=1, keepdim=True) + 1e-8)  # (D, M)

        # Multi-layer message passing
        for i in range(self.num_layers):
            # Disease receives from miRNA
            msg_m2d = torch.mm(A_dm_norm, h_m)  # (D, hid_feats)
            msg_m2d = self.m2d_layers[i](msg_m2d)

            # miRNA receives from disease
            msg_d2m = torch.mm(A_md_norm, h_d)  # (M, hid_feats)
            msg_d2m = self.d2m_layers[i](msg_d2m)

            # Attention-weighted gated update for miRNA
            m_cat = torch.cat([h_m, msg_d2m], dim=1)
            m_attn = torch.sigmoid(self.attn_m(m_cat))
            h_m = h_m + m_attn * msg_d2m

            # Attention-weighted gated update for disease
            d_cat = torch.cat([h_d, msg_m2d], dim=1)
            d_attn = torch.sigmoid(self.attn_d(d_cat))
            h_d = h_d + d_attn * msg_m2d

        return h_m, h_d


# =============================================================================
# MLP Predictor
# =============================================================================

class MLPPredictor(nn.Module):
    """MLP predictor for link prediction."""

    def __init__(self, input_dim, hidden_dims=[256, 128, 1], dropout=0.2):
        super(MLPPredictor, self).__init__()
        layers = []
        current_dim = input_dim

        for i, next_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(current_dim, next_dim))
            if i < len(hidden_dims) - 1:
                layers.append(nn.ReLU(inplace=True))
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
            current_dim = next_dim

        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x)


# =============================================================================
# Main CAMDA Model
# =============================================================================

class CAMDA(nn.Module):
    """
    CAMDA: Contrastive and Meta-path Aware Learning for miRNA-Disease Association Prediction

    Architecture:
        1. Specific View (Z): Path-specific GCN encoders for each meta-path
        2. Consensus View (H): Shared GCN encoder across all meta-paths
        3. Heterogeneous View (S): Cross-type message passing on bipartite graph

    The model learns node representations from three complementary views
    and aligns them using multi-view contrastive learning.

    Args:
        miRNA_number: Number of miRNAs
        disease_number: Number of diseases
        hid_feats: Hidden feature dimension
        num_metapaths: Number of meta-paths
        gcn_layers: Number of GCN layers
        dropout: Dropout rate
    """

    def __init__(self, miRNA_number, disease_number, hid_feats=256,
                 num_metapaths=3, gcn_layers=3, dropout=0.1):
        super(CAMDA, self).__init__()

        self.num_metapaths = num_metapaths
        self.hid_feats = hid_feats
        self.miRNA_number = miRNA_number
        self.disease_number = disease_number

        # Feature projection layers
        self.lin_m = nn.Linear(miRNA_number, hid_feats)
        self.lin_d = nn.Linear(disease_number, hid_feats)

        # Specific encoders (one per metapath) - path-specific parameters
        self.specific_encoders = nn.ModuleList(
            [GCN(hid_feats, hid_feats, num_layers=gcn_layers, dropout=dropout)
             for _ in range(num_metapaths)]
        )

        # Consensus encoder (shared across all metapaths)
        self.consensus_encoder = GCN(hid_feats, hid_feats, num_layers=gcn_layers, dropout=dropout)

        # Heterogeneous graph encoder (cross-type message passing)
        self.hetero_encoder = HeteroGraphEncoder(hid_feats, num_layers=2, dropout=dropout)

        # Attention mechanisms for metapath fusion
        self.specific_attention = Attention(hid_feats, hidden_size=128)
        self.consensus_attention = Attention(hid_feats, hidden_size=128)

    def forward(self, metapath_adjs, features, target_type, A_md=None, h_m_proj=None, h_d_proj=None):
        """
        Forward pass for one type of node (miRNA or disease).

        Args:
            metapath_adjs: List of meta-path adjacency matrices
            features: Node features (identity matrix)
            target_type: 'miRNA' or 'disease'
            A_md: miRNA-disease association matrix (for hetero encoder)
            h_m_proj: Projected miRNA features (for hetero encoder)
            h_d_proj: Projected disease features (for hetero encoder)

        Returns:
            Z: Specific view embedding (path-specific)
            H: Consensus view embedding (shared)
            S: Heterogeneous view embedding (cross-type)
        """
        # Project features
        if target_type == 'miRNA':
            projected_features = F.elu(self.lin_m(features))
        else:
            projected_features = F.elu(self.lin_d(features))

        # Specific view: separate encoder per metapath
        specific_embs = []
        for i, adj in enumerate(metapath_adjs):
            specific_embs.append(self.specific_encoders[i](adj, projected_features))
        specific_embs = torch.stack(specific_embs, dim=1)

        # Consensus view: shared encoder for all metapaths
        consensus_embs = []
        for adj in metapath_adjs:
            consensus_embs.append(self.consensus_encoder(adj, projected_features))
        consensus_embs = torch.stack(consensus_embs, dim=1)

        # Attention-weighted fusion
        Z = self.specific_attention(specific_embs)  # Specific view
        H = self.consensus_attention(consensus_embs)  # Consensus view

        # Heterogeneous view: cross-type message passing
        if A_md is not None and h_m_proj is not None and h_d_proj is not None:
            h_m_het, h_d_het = self.hetero_encoder(A_md, h_m_proj, h_d_proj)
            if target_type == 'miRNA':
                S = h_m_het
            else:
                S = h_d_het
        else:
            # Fallback: use projected features
            S = projected_features

        return Z, H, S, projected_features
