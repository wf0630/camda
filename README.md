# CAMDA: Contrastive and Meta-path Aware Learning for miRNA–Disease Association Prediction

This directory contains the minimal implementation used in the PeerJ revision. It trains CAMDA on the HMDD v3.2 dataset with a single training script.

## Requirements

- Python >= 3.7
- PyTorch >= 1.10
- NumPy >= 1.19
- Pandas >= 1.3

Install dependencies:
```bash
pip install -r requirements.txt
```

## Data

The `data/` directory contains the processed HMDD v3.2 dataset with:
- 853 miRNAs
- 591 diseases
- 12,446 known miRNA–disease associations

Required files:
- `m_d.csv`: miRNA–disease association matrix
- `m_fs.csv`: miRNA functional similarity
- `m_gs.csv`: miRNA Gaussian similarity
- `m_ss.csv`: miRNA sequence similarity
- `d_ss.csv`: disease semantic similarity
- `d_gs.csv`: disease Gaussian similarity
- `d_ts.csv`: disease functional similarity
- `miRNA_name.csv`: miRNA names
- `disease_name.csv`: disease names

## Training

Run training with default settings:
```bash
python train.py
```

Specify main hyperparameters if needed (e.g. paper setting):
```bash
python train.py --epochs 2000 --lr 0.0005 --hid_feats 256 --seed 42
```
