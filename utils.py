"""
Utility functions for CAMDA model.

Contains:
- Data loading functions
- Meta-path adjacency matrix construction
- GIP (Gaussian Interaction Profile) computation
- Random seed setting
"""

import os
import random
import numpy as np
import torch


def set_seed(seed):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_gaussian(adj):
    """
    Compute Gaussian Interaction Profile (GIP) kernel similarity.

    GIP captures the topological similarity between nodes based on their
    interaction profiles (rows of the adjacency matrix).

    Args:
        adj: Association matrix (N x M)

    Returns:
        GIP similarity matrix (N x N)
    """
    if isinstance(adj, torch.Tensor):
        X = adj.detach().cpu().numpy()
    else:
        X = adj
    X = np.asarray(X, dtype=np.float64)

    # Compute squared distances
    sq = np.sum(X * X, axis=1, keepdims=True)
    dists = sq + sq.T - 2.0 * (X @ X.T)
    dists = np.maximum(dists, 0.0)

    # Compute bandwidth parameter gamma
    sumnorm = float(np.sum(sq))
    gamma = 1.0 / ((sumnorm / X.shape[0]) + 1e-8)

    return np.exp(-gamma * dists)


def k_matrix(matrix, k=20):
    """
    Build k-nearest neighbor adjacency matrix.

    Args:
        matrix: Similarity matrix
        k: Number of nearest neighbors

    Returns:
        Sparse KNN adjacency matrix
    """
    num = matrix.shape[0]
    knn_graph = np.zeros(matrix.shape)
    idx_sort = np.argsort(-matrix, axis=1)

    for i in range(num):
        knn_graph[i, idx_sort[i, :k]] = matrix[i, idx_sort[i, :k]]
        knn_graph[idx_sort[i, :k], i] = matrix[idx_sort[i, :k], i]

    return knn_graph + np.eye(num)


def build_metapath_adjs(md_adj, mf, dss, knn_k=20, binarize=True):
    """
    Build adjacency matrices for different meta-paths.

    Meta-paths:
    - M-D-M: miRNA -> Disease -> miRNA
    - M-M-M: miRNA -> miRNA -> miRNA (based on KNN similarity)
    - D-M-D: Disease -> miRNA -> Disease
    - D-D-D: Disease -> Disease -> Disease (based on KNN similarity)
    - M-D-D-M: miRNA -> Disease -> Disease -> miRNA
    - D-M-M-D: Disease -> miRNA -> miRNA -> Disease

    Args:
        md_adj: miRNA-disease association matrix
        mf: miRNA similarity matrix
        dss: Disease similarity matrix
        knn_k: Number of neighbors for KNN graph
        binarize: Whether to binarize adjacency matrices

    Returns:
        Dictionary of meta-path adjacency matrices
    """
    if isinstance(md_adj, torch.Tensor):
        A_md = md_adj.numpy()
    else:
        A_md = md_adj

    # Build KNN graphs from similarity matrices
    A_mm = k_matrix(mf, k=knn_k)
    A_dd = k_matrix(dss, k=knn_k)

    # 3-hop meta-paths
    adj_mdm = A_md @ A_md.T        # M-D-M
    adj_mmm = A_mm                  # M-M-M (similarity-based)
    adj_dmd = A_md.T @ A_md        # D-M-D
    adj_ddd = A_dd                  # D-D-D (similarity-based)

    # 4-hop meta-paths
    adj_mddm = A_md @ A_dd @ A_md.T    # M-D-D-M
    adj_dmmd = A_md.T @ A_mm @ A_md    # D-M-M-D

    metapath_adjs = {
        'mdm': adj_mdm,
        'mmm': adj_mmm,
        'dmd': adj_dmd,
        'ddd': adj_ddd,
        'mddm': adj_mddm,
        'dmmd': adj_dmmd
    }

    if binarize:
        for key, matrix in metapath_adjs.items():
            binarized = np.where(matrix > 0, 1.0, 0.0)
            np.fill_diagonal(binarized, 0)
            metapath_adjs[key] = binarized

    return metapath_adjs


def load_data(data_dir):
    """
    Load HMDD v3.2 data from ISFNMDA format.

    Args:
        data_dir: Path to data directory

    Returns:
        data: Dictionary containing:
            - md_matrix: miRNA-disease association matrix
            - mf: Integrated miRNA similarity
            - dss: Integrated disease similarity
            - miRNA_names: miRNA names
            - disease_names: Disease names
    """
    import pandas as pd

    print(f"Loading data from: {data_dir}")

    # Load similarity matrices (3 types each)
    m_fs = np.loadtxt(os.path.join(data_dir, 'm_fs.csv'), delimiter=',', dtype=np.float64)
    m_gs = np.loadtxt(os.path.join(data_dir, 'm_gs.csv'), delimiter=',', dtype=np.float64)
    m_ss = np.loadtxt(os.path.join(data_dir, 'm_ss.csv'), delimiter=',', dtype=np.float64)

    d_gs = np.loadtxt(os.path.join(data_dir, 'd_gs.csv'), delimiter=',', dtype=np.float64)
    d_ss = np.loadtxt(os.path.join(data_dir, 'd_ss.csv'), delimiter=',', dtype=np.float64)
    d_ts = np.loadtxt(os.path.join(data_dir, 'd_ts.csv'), delimiter=',', dtype=np.float64)

    # Load association matrix
    md_matrix = np.loadtxt(os.path.join(data_dir, 'm_d.csv'), delimiter=',', dtype=np.float64)

    # Integrate similarities (average of three types)
    mf = (m_fs + m_gs + m_ss) / 3.0
    dss = (d_gs + d_ss + d_ts) / 3.0

    # Load names if available
    try:
        miRNA_names = pd.read_csv(os.path.join(data_dir, 'miRNA_name.csv'))['miRNA'].values
        disease_names = pd.read_csv(os.path.join(data_dir, 'disease_name.csv'))['DiseaseName'].values
    except:
        miRNA_names = np.array([f'm{i}' for i in range(mf.shape[0])])
        disease_names = np.array([f'd{i}' for i in range(dss.shape[0])])

    miRNA_number = mf.shape[0]
    disease_number = dss.shape[0]
    num_associations = int(np.sum(md_matrix))

    print(f"  miRNA: {miRNA_number}, Disease: {disease_number}")
    print(f"  Known associations: {num_associations}")
    print(f"  Integrated miRNA similarity: mean={mf.mean():.4f}")
    print(f"  Integrated disease similarity: mean={dss.mean():.4f}")

    data = {
        'md_matrix': md_matrix,
        'mf': mf,
        'dss': dss,
        'miRNA_names': miRNA_names,
        'disease_names': disease_names,
        'miRNA_number': miRNA_number,
        'disease_number': disease_number
    }

    return data
