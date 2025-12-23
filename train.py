"""
CAMDA Training Script

Train CAMDA model with full dataset (no train/test split).
For open-source release - users can run experiments directly.

Usage:
    python train.py [--seed SEED] [--epochs EPOCHS] [--lr LR]
"""

import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import CAMDA, MLPPredictor
from utils import set_seed, load_data, build_metapath_adjs


def symmetric_infonce(view1, view2, temperature=0.1):
    """
    Symmetric InfoNCE loss for contrastive learning.

    Aligns two views by maximizing agreement between corresponding nodes.
    L(v1, v2) + L(v2, v1) for bidirectional consistency.

    Args:
        view1: First view embeddings (N, D)
        view2: Second view embeddings (N, D)
        temperature: Temperature parameter

    Returns:
        InfoNCE loss
    """
    # Normalize embeddings
    v1_norm = F.normalize(view1, dim=1)
    v2_norm = F.normalize(view2, dim=1)

    # Compute similarity matrix
    logits = torch.mm(v1_norm, v2_norm.t()) / temperature
    labels = torch.arange(logits.shape[0], device=logits.device)

    # Bidirectional contrastive loss
    loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)) / 2
    return loss


def unified_contrastive_loss(Z_m, H_m, S_m, Z_d, H_d, S_d, temperature=0.1):
    """
    Unified contrastive loss for three-view representation learning.

    Aligns three views pairwise using symmetric InfoNCE:
    - Z (Specific) <-> H (Consensus)
    - Z (Specific) <-> S (Heterogeneous)
    - H (Consensus) <-> S (Heterogeneous)

    This corresponds to Eq.(12) in the paper:
    L_contrastive = (1/6) * sum of all pairwise losses

    Args:
        Z_m, H_m, S_m: miRNA embeddings from three views
        Z_d, H_d, S_d: Disease embeddings from three views
        temperature: Temperature parameter

    Returns:
        Unified contrastive loss
    """
    # miRNA: three-view pairwise alignment
    loss_zh_m = symmetric_infonce(Z_m, H_m, temperature)
    loss_zs_m = symmetric_infonce(Z_m, S_m, temperature)
    loss_hs_m = symmetric_infonce(H_m, S_m, temperature)

    # Disease: three-view pairwise alignment
    loss_zh_d = symmetric_infonce(Z_d, H_d, temperature)
    loss_zs_d = symmetric_infonce(Z_d, S_d, temperature)
    loss_hs_d = symmetric_infonce(H_d, S_d, temperature)

    # Average all 6 pairwise losses
    total_loss = (loss_zh_m + loss_zs_m + loss_hs_m + loss_zh_d + loss_zs_d + loss_hs_d) / 6.0

    return total_loss


def prepare_all_samples(md_matrix):
    """
    Prepare all samples for full training.

    Args:
        md_matrix: miRNA-disease association matrix

    Returns:
        all_samples: All samples with labels (miRNA_idx, disease_idx, label)
    """
    pos_samples = []
    neg_samples = []

    for i in range(md_matrix.shape[0]):
        for j in range(md_matrix.shape[1]):
            if md_matrix[i, j] == 1:
                pos_samples.append([i, j, 1])
            else:
                neg_samples.append([i, j, 0])

    # Balance positive and negative samples (1:1 ratio)
    np.random.shuffle(neg_samples)
    neg_samples = neg_samples[:len(pos_samples)]

    all_samples = np.array(pos_samples + neg_samples)
    np.random.shuffle(all_samples)

    print(f"  Total samples: {len(all_samples)} ({len(pos_samples)} pos, {len(neg_samples)} neg)")

    return all_samples


def train_epoch(model, predictor, optimizer, train_samples,
                metapath_adjs_m, metapath_adjs_d, md_adj, device, args):
    """Train one epoch."""
    model.train()
    predictor.train()

    # Node features (identity matrix)
    feat_m = torch.eye(args.miRNA_number, device=device)
    feat_d = torch.eye(args.disease_number, device=device)

    # Project features for heterogeneous encoder
    h_m_proj = F.elu(model.lin_m(feat_m))
    h_d_proj = F.elu(model.lin_d(feat_d))

    # Forward pass for miRNA (with heterogeneous encoder)
    Z_m, H_m, S_m, _ = model(metapath_adjs_m, feat_m, 'miRNA',
                              A_md=md_adj, h_m_proj=h_m_proj, h_d_proj=h_d_proj)

    # Forward pass for disease (with heterogeneous encoder)
    Z_d, H_d, S_d, _ = model(metapath_adjs_d, feat_d, 'disease',
                              A_md=md_adj, h_m_proj=h_m_proj, h_d_proj=h_d_proj)

    # Concatenate three views for final embedding
    emb_m = torch.cat([Z_m, H_m, S_m], dim=1)
    emb_d = torch.cat([Z_d, H_d, S_d], dim=1)

    # Prepare batch
    m_indices = torch.LongTensor(train_samples[:, 0]).to(device)
    d_indices = torch.LongTensor(train_samples[:, 1]).to(device)
    labels = torch.FloatTensor(train_samples[:, 2]).to(device)

    # Get embeddings for training pairs
    m_embs = emb_m[m_indices]
    d_embs = emb_d[d_indices]

    # Predict
    pair_features = torch.cat([m_embs, d_embs], dim=1)
    logits = predictor(pair_features).squeeze()
    preds = torch.sigmoid(logits)

    # Prediction loss (BCE)
    pred_loss = F.binary_cross_entropy(preds, labels)

    # Unified three-view contrastive loss
    cl_loss = unified_contrastive_loss(Z_m, H_m, S_m, Z_d, H_d, S_d, args.temperature)

    # Total loss
    total_loss = pred_loss + args.lambda_cl * cl_loss

    # Backward
    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()

    return total_loss.item(), pred_loss.item(), cl_loss.item()


def main():
    parser = argparse.ArgumentParser(description='CAMDA Training')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--epochs', type=int, default=2000, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.0005, help='Learning rate')
    parser.add_argument('--hid_feats', type=int, default=256, help='Hidden feature dimension')
    parser.add_argument('--gcn_layers', type=int, default=3, help='Number of GCN layers')
    parser.add_argument('--dropout', type=float, default=0.3, help='Dropout rate')
    parser.add_argument('--knn_k', type=int, default=20, help='KNN neighbors for similarity graph')
    parser.add_argument('--lambda_cl', type=float, default=0.8, help='Contrastive loss weight')
    parser.add_argument('--temperature', type=float, default=0.1, help='Temperature for contrastive loss')
    parser.add_argument('--data_dir', type=str, default='data', help='Data directory')
    args = parser.parse_args()

    # Set random seed
    set_seed(args.seed)

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load data
    data = load_data(args.data_dir)
    args.miRNA_number = data['miRNA_number']
    args.disease_number = data['disease_number']

    md_matrix = data['md_matrix']

    # Prepare all samples for training
    print(f"\nPreparing training samples...")
    train_samples = prepare_all_samples(md_matrix)

    # Build meta-path adjacency matrices (using full association matrix)
    print(f"\nBuilding meta-path adjacency matrices...")
    metapath_adjs = build_metapath_adjs(
        md_matrix, data['mf'], data['dss'],
        knn_k=args.knn_k, binarize=True
    )

    # Separate miRNA and disease meta-paths
    miRNA_metapaths = ['mdm', 'mmm', 'mddm']
    disease_metapaths = ['dmd', 'ddd', 'dmmd']

    metapath_adjs_m = [torch.FloatTensor(metapath_adjs[mp]).to(device) for mp in miRNA_metapaths]
    metapath_adjs_d = [torch.FloatTensor(metapath_adjs[mp]).to(device) for mp in disease_metapaths]

    # Full association matrix for heterogeneous encoder
    md_adj_tensor = torch.FloatTensor(md_matrix).to(device)

    num_metapaths = len(miRNA_metapaths)

    # Initialize model
    print(f"\nInitializing CAMDA model...")
    print(f"  - Specific View: {num_metapaths} path-specific GCN encoders")
    print(f"  - Consensus View: 1 shared GCN encoder")
    print(f"  - Heterogeneous View: Cross-type message passing on A_md")

    model = CAMDA(
        miRNA_number=args.miRNA_number,
        disease_number=args.disease_number,
        hid_feats=args.hid_feats,
        num_metapaths=num_metapaths,
        gcn_layers=args.gcn_layers,
        dropout=args.dropout
    ).to(device)

    # Predictor (input: 3 views * 2 nodes * hid_feats)
    predictor_input_dim = args.hid_feats * 3 * 2
    predictor = MLPPredictor(
        input_dim=predictor_input_dim,
        hidden_dims=[256, 128, 1],
        dropout=0.3
    ).to(device)

    # Optimizer
    all_params = list(model.parameters()) + list(predictor.parameters())
    optimizer = torch.optim.Adam(all_params, lr=args.lr, weight_decay=1e-5)

    # Training
    print(f"\nTraining for {args.epochs} epochs...")
    print("-" * 50)

    for epoch in range(1, args.epochs + 1):
        total_loss, pred_loss, cl_loss = train_epoch(
            model, predictor, optimizer, train_samples,
            metapath_adjs_m, metapath_adjs_d, md_adj_tensor,
            device, args
        )

        # Print every 100 epochs
        if epoch % 100 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:4d} | Loss: {total_loss:.4f} | Pred: {pred_loss:.4f} | CL: {cl_loss:.4f}")

    print("-" * 50)
    print(f"\nTraining completed.")


if __name__ == '__main__':
    main()
