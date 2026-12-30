#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
HGNN (Hypergraph Neural Network) + Transformer training script.
Uses hypergraph convolution to encode cell-level structure.
"""

# Import system and process management related libraries
import os
import sys
import subprocess
import time
import psutil
import math

# Import deep learning framework
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
import numpy as np
import anndata
import pandas as pd

from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from tqdm import tqdm

from torch.utils.data import Dataset, DataLoader
import h5py
from scipy import sparse
from sklearn.metrics import average_precision_score

# Streaming data loading
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from streaming_utils import create_streaming_dataloader, create_streaming_anndata, StreamingAnnData

# Data path and result path
DATA_PATH = os.path.join(os.environ.get("AICELL_DATA_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")), "")
RESULT_PATH = os.path.join(os.environ.get("AICELL_RESULTS_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")), "HGNN-TF", "")
os.makedirs(RESULT_PATH, exist_ok=True)


class HGNN_conv(nn.Module):
    """Hypergraph convolution layer - core components"""
    def __init__(self, in_ft, out_ft, bias=True):
        super(HGNN_conv, self).__init__()
        self.weight = Parameter(torch.Tensor(in_ft, out_ft))
        if bias:
            self.bias = Parameter(torch.Tensor(out_ft))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, x, G):
        x = x.matmul(self.weight)
        if self.bias is not None:
            x = x + self.bias
        x = G.matmul(x)
        return x


def Eu_dis(x):
    """Calculate the Euclidean distance matrix between nodes"""
    x = np.asarray(x, dtype=np.float32)
    aa = np.sum(x ** 2, axis=1, keepdims=True)
    ab = x @ x.T
    dist_mat = aa + aa.T - 2 * ab
    dist_mat[dist_mat < 0] = 0
    dist_mat = np.sqrt(dist_mat)
    dist_mat = np.maximum(dist_mat, dist_mat.T)
    return dist_mat


def generate_G_from_H(H):
    """
    From the hypergraph correlation matrix H Compute the Laplacian matrix of a hypergraph G
    G = D_v^(-1/2) * H * W * D_e^(-1) * H^T * D_v^(-1/2)
    """
    H = np.array(H).astype(np.float64)
    n_edge = H.shape[1]
    
    W = np.ones(n_edge)
    DV = np.sum(H * W, axis=1)
    DE = np.sum(H, axis=0)
    
    invDE = np.asmatrix(np.diag(np.power(DE, -1)))
    DV2 = np.asmatrix(np.diag(np.power(DV, -0.5)))
    W = np.asmatrix(np.diag(W))
    H = np.asmatrix(H)
    HT = H.T
    
    G = DV2 * H * W * invDE * HT * DV2
    return np.array(G)


def construct_H_with_KNN(X_np, k_neig=10, is_probH=True, m_prob=1):
    """
    Based onKNNConstruct a hypergraph correlation matrix H
    Each node serves as a hyperedge center, connecting its k nearest neighbor
    """
    n_obj = X_np.shape[0]
    n_edge = n_obj
    H = np.zeros((n_obj, n_edge))
    
    dis_mat = Eu_dis(X_np)
    
    for center_idx in range(n_obj):
        dis_vec = np.asarray(dis_mat[center_idx]).flatten()  # Cast to 1D
        nearest_idx = np.argsort(dis_vec)[:k_neig]  # Take directly beforeka
        
        avg_dis = np.average(dis_vec)
        if avg_dis == 0:
            avg_dis = 1.0
        
        # Make sure the central node is in the nearest neighbor list
        nearest_list = nearest_idx.tolist()
        if center_idx not in nearest_list:
            nearest_list.append(center_idx)
        
        for node_idx in nearest_list[:k_neig]:
            if is_probH:
                dist_val = dis_vec[node_idx]
                H[node_idx, center_idx] = np.exp(-dist_val ** 2 / (m_prob * avg_dis) ** 2)
            else:
                H[node_idx, center_idx] = 1.0
    
    return H


class HGNNEncoder(nn.Module):
    """HGNN hypergraph encoder"""
    def __init__(self, in_dim, hidden_dim, dropout=0.1):
        super(HGNNEncoder, self).__init__()
        self.dropout = dropout
        self.hgc1 = HGNN_conv(in_dim, hidden_dim)
        self.hgc2 = HGNN_conv(hidden_dim, hidden_dim)
        self.layer_norm1 = nn.LayerNorm(hidden_dim)
        self.layer_norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, x, G):
        h = F.relu(self.hgc1(x, G))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.layer_norm1(h)
        
        h = F.relu(self.hgc2(h, G))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.layer_norm2(h)
        
        return h


def setup_cuda_environment():
    """Automatically setCUDAenvironment variables"""
    conda_prefix = os.environ.get('CONDA_PREFIX')
    if conda_prefix:
        cuda_lib_path = os.path.join(conda_prefix, 'lib')
        current_ld_path = os.environ.get('LD_LIBRARY_PATH', '')
        if os.path.exists(cuda_lib_path) and cuda_lib_path not in current_ld_path:
            new_ld_path = f"{cuda_lib_path}:{current_ld_path}" if current_ld_path else cuda_lib_path
            os.environ['LD_LIBRARY_PATH'] = new_ld_path
            print(f"Automatically setLD_LIBRARY_PATH: {new_ld_path}")
    else:
        env_path = sys.prefix
        cuda_lib_path = os.path.join(env_path, 'lib')
        current_ld_path = os.environ.get('LD_LIBRARY_PATH', '')
        if os.path.exists(cuda_lib_path) and cuda_lib_path not in current_ld_path:
            new_ld_path = f"{cuda_lib_path}:{current_ld_path}" if current_ld_path else cuda_lib_path
            os.environ['LD_LIBRARY_PATH'] = new_ld_path
            print(f"Automatically setLD_LIBRARY_PATH: {new_ld_path}")


def check_and_install_dependencies():
    """Check and install necessary dependencies"""
    required_packages = ['anndata', 'h5py', 'scipy', 'tqdm', 'pandas', 'numpy', 'torch', 'matplotlib']
    missing_packages = []
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"Installing missing packages: {missing_packages}")
        for package in missing_packages:
            try:
                subprocess.check_call([sys.executable, '-m', 'pip', 'install', package])
                print(f"  ✓ Installed {package}")
            except subprocess.CalledProcessError:
                print(f"  ✗ Installation {package} failed")
                return False
    else:
        print("✓ All dependent packages have been installed")
    
    return True


def get_user_inputs():
    """Get the data path entered by the user andGPUNo."""
    print("=" * 60)
    print("HGNN + hypergraph + Transformer Model training")
    print("=" * 60)
    
    data_path = input("Please enter data path (For example: /path/to/dataset or /path/to/file.h5ad): ").strip()
    if not data_path:
        print("Error: Data path cannot be empty")
        sys.exit(1)
    
    if not os.path.exists(data_path):
        print(f"Error: path does not exist: {data_path}")
        sys.exit(1)
    
    while True:
        try:
            gpu_id = input("Please enterGPUNo. (0-7, input-1useCPU): ").strip()
            gpu_id = int(gpu_id)
            if gpu_id == -1:
                device = torch.device("cpu")
                print("useCPUtraining")
                break
            elif 0 <= gpu_id <= 7:
                if torch.cuda.is_available() and gpu_id < torch.cuda.device_count():
                    device = torch.device(f"cuda:{gpu_id}")
                    print(f"useGPU {gpu_id} training")
                    break
                else:
                    print(f"Error: GPU {gpu_id} Not available or does not exist")
            else:
                print("Error: GPUThe number should be in0-7between, or enter-1useCPU")
        except ValueError:
            print("Error: Please enter a valid number")
    
    result_path = f"./hgnn_auto_env_gpu{gpu_id if gpu_id != -1 else 'cpu'}"
    os.makedirs(result_path, exist_ok=True)
    print(f"The results will be saved to: {result_path}")
    
    return data_path, device, result_path


class MemoryTracker:
    """Memory tracker class"""
    def __init__(self):
        self.max_memory = 0
        self.memory_history = []
        self.start_time = None
        self.epoch_times = []
        
    def start(self):
        self.start_time = time.time()
        self.max_memory = 0
        self.memory_history = []
        
    def update(self):
        process = psutil.Process(os.getpid())
        mem = process.memory_info().rss / 1024 / 1024
        self.memory_history.append(mem)
        if mem > self.max_memory:
            self.max_memory = mem
        return mem
        
    def record_epoch_time(self):
        if self.start_time:
            elapsed = time.time() - self.start_time
            self.epoch_times.append(elapsed)
            
    def get_total_time(self):
        if self.start_time:
            return time.time() - self.start_time
        return 0
        
    def get_formatted_time(self, seconds):
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"


class HGNNTransformerModel(nn.Module):
    """
    HGNN (Hypergraph Neural Network) + Transformer Mixed model
    Using hypergraph convolution instead of traditionalGCN, can capture higher-order relationships
    """
    def __init__(
        self,
        num_genes,
        num_classes,
        pert_names,
        d_model=128,
        nhead=4,
        num_layers=3,
        dim_feedforward=512,
        dropout=0.1,
        hyper_k=10,
        same_pert_weight=0.5,
        loss_weights=None,
    ):
        super(HGNNTransformerModel, self).__init__()
        self.d_model = d_model
        self.hyper_k = hyper_k
        self.same_pert_weight = same_pert_weight
        self.pert_names = pert_names
        self.pert_to_idx = {name: idx for idx, name in enumerate(pert_names)}
        
        self.loss_weights = loss_weights or {
            "mse": 0.7,
            "correlation": 0.2,
            "regularization": 0.1,
        }

        self.embedding = nn.Embedding(num_embeddings=len(pert_names), embedding_dim=d_model)
        
        self.hgnn_encoder = HGNNEncoder(in_dim=num_genes, hidden_dim=d_model, dropout=dropout)
        
        self.graph_proj = nn.Linear(d_model, d_model)
        
        self.pos_encoding = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="relu",
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.output = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, num_classes),
        )

        self._init_weights()
        self.last_G = None

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.02)

    def build_hypergraph_G(self, x, pert_indices=None, k=10):
        """
        Construct the hypergraph Laplacian matrix G
        steps: Features X → Hypergraph correlation matrix H → Laplacian matrix G
        """
        X_np = x.detach().cpu().numpy()
        
        H = construct_H_with_KNN(X_np, k_neig=k, is_probH=True, m_prob=1)
        
        G_np = generate_G_from_H(H)
        
        G = torch.tensor(G_np, dtype=torch.float32, device=x.device)
        
        batch_size = x.size(0)
        
        if pert_indices is not None:
            same_pert = (pert_indices.unsqueeze(1) == pert_indices.unsqueeze(0)).float()
            same_pert = same_pert * self.same_pert_weight
            G = G + same_pert
        
        G = (G + G.t()) / 2
        
        diag_val = torch.diag(G).mean() * 0.1
        G = G + torch.eye(batch_size, device=x.device) * diag_val.abs().clamp(min=0.01)
        
        row_sum = G.sum(dim=1, keepdim=True)
        G = G / (row_sum + 1e-8)
        
        self.last_G = G
        return G

    def aggregate_graph_context(self, cell_embeddings, pert_indices):
        graph_context = torch.zeros_like(cell_embeddings)
        
        unique_indices = torch.unique(pert_indices)
        for idx in unique_indices:
            mask = pert_indices == idx
            mean_emb = cell_embeddings[mask].mean(dim=0, keepdim=True)
            graph_context[mask] = mean_emb
        
        return graph_context

    def forward(self, indices, graph_context=None, return_embedding=False):
        pert_emb = self.embedding(indices)
        
        if graph_context is not None:
            pert_emb = pert_emb + self.graph_proj(graph_context)
        
        x = pert_emb.unsqueeze(1)
        x = x + self.pos_encoding
        
        encoded = self.transformer_encoder(x)
        out = encoded.squeeze(1)
        
        final_out = self.output(out)
        
        if return_embedding:
            return final_out, out
        return final_out

def load_molecule_info_as_anndata(h5_path, max_cells=None):
    """will 10x molecule_info.h5 Convert to AnnData Format"""
    print(f"  Process: {os.path.basename(h5_path)}")
    
    with h5py.File(h5_path, 'r') as f:
        # Read molecular information
        barcodes = f['barcode'][:]      # barcode
        genes = f['gene'][:]           # geneID
        umis = f['umi'][:]             # UMIcount
        gene_names_bytes = f['gene_names'][:]  # Gene name (bytes)
        # Decoding gene names
        gene_names = [g.decode('utf-8') for g in gene_names_bytes]
    
    # Get unique barcode and its index
    unique_barcodes, barcode_indices = np.unique(barcodes, return_inverse=True)
    n_cells = len(unique_barcodes)
    n_genes = len(gene_names)
    
    # If the maximum number of cells is set, random sampling
    if max_cells and n_cells > max_cells:
        selected = np.random.choice(n_cells, max_cells, replace=False)
        mask = np.isin(barcode_indices, selected)
        barcode_indices = barcode_indices[mask]
        umis = umis[mask]
        genes = genes[mask]
        n_cells = max_cells
    
    print(f"    Number of cells: {n_cells}, number of genes: {n_genes}")
    
    # Prepare sparse matrix data
    rows = barcode_indices
    cols = genes.astype(np.int64)
    cols = np.clip(cols, 0, n_genes - 1)  # Make sure the column index is within the valid range
    
    data = umis.astype(np.float32)  # Convert data to floating point type
    mask = rows < n_cells  # Filter invalid indexes
    data = data[mask]
    rows = rows[mask]
    cols = cols[mask]
    # Create a sparse matrix
    X = sparse.csr_matrix((data, (rows, cols)), shape=(n_cells, n_genes))
    
    # createAnnDataobject
    adata = anndata.AnnData(
        X=X,  # expression matrix
        var=pd.DataFrame(index=gene_names),  # genetic information
        obs=pd.DataFrame(index=[f"cell_{i}" for i in range(n_cells)])  # cell information
    )
    
    return adata

def load_data(data_path):
    """
    Generic data loading function
    The following formats are supported:
    1. Folder path: autoload all .h5 or .h5ad File
    2. single .h5 File:10x molecule_info.h5 Format
    3. single .h5ad File:AnnData Format
    """
    print(f"\nLoad data: {data_path}")
    
    if os.path.isfile(data_path):
        # If it is a single file
        if data_path.endswith('.h5ad'):
            print(f"  Load AnnData File: {os.path.basename(data_path)}")
            adata = anndata.read_h5ad(data_path)
            print(f"  data shape: {adata.shape}")
            return adata
        elif data_path.endswith('.h5'):
            print(f"  try to load .h5 File: {os.path.basename(data_path)}")
            try:
                # try asAnnDataLoad
                adata = anndata.read_h5ad(data_path)
                print(f"  as AnnData Loading successful, data shape: {adata.shape}")
                return adata
            except Exception:
                # as10xMolecular information loading
                print(f"  as 10x molecule_info Load...")
                adata = load_molecule_info_as_anndata(data_path)
                return adata
        else:
            raise ValueError(f"Unsupported file format: {data_path}")
    
    elif os.path.isdir(data_path):
        # If it is a folder, find all.h5and.h5adFile
        h5_files = sorted([f for f in os.listdir(data_path) if f.endswith('.h5')])
        h5ad_files = sorted([f for f in os.listdir(data_path) if f.endswith('.h5ad')])
        
        all_files = h5_files + h5ad_files
        print(f"found {len(all_files)} data files ({len(h5_files)} .h5, {len(h5ad_files)} .h5ad)")
        
        if len(all_files) == 0:
            raise ValueError(f"Data file not found: {data_path}")
        
        adatas = []
        for f in all_files:
            fp = os.path.join(data_path, f)
            if f.endswith('.h5ad'):
                print(f"  Load: {f}")
                ad = anndata.read_h5ad(fp)
                adatas.append(ad)
            elif f.endswith('.h5'):
                print(f"  Process: {f}")
                try:
                    # try asAnnDataLoad
                    ad = anndata.read_h5ad(fp)
                    print(f"    as AnnData Loaded successfully, shape: {ad.shape}")
                    adatas.append(ad)
                except Exception:
                    # as10xMolecular information loading
                    print(f"    as 10x molecule_info Load...")
                    ad = load_molecule_info_as_anndata(fp)
                    adatas.append(ad)
        
        if len(adatas) == 1:
            print(f"data shape: {adatas[0].shape}")
            return adatas[0]
        
        print("\nMerge data...")
        adatas_clean = []
        for ad in adatas:
            # Remove duplicate observations and variable indexes
            ad = ad[~ad.obs.index.duplicated(keep="first")].copy()
            ad = ad[:, ~ad.var.index.duplicated(keep="first")].copy()
            adatas_clean.append(ad)
        
        # merge allAnnDataobject
        combined = anndata.concat(adatas_clean, join="outer")
        print(f"Merged data shape: {combined.shape}")
        
        return combined
    
    else:
        raise ValueError(f"path does not exist: {data_path}")

class PerturbDataset(Dataset):
    """Perturbed Dataset Class"""
    def __init__(self, adata, pert_names_list, pert_to_idx):
        self.X_sparse = adata.X  # expression matrix
        self.n_cells = adata.n_obs  # number of cells
        self.n_genes = adata.n_vars  # number of genes
        self.pert_names_list = pert_names_list  # Perturbation name list
        self.pert_to_idx = pert_to_idx  # Perturbation to index mapping

    def __len__(self):
        return self.n_cells  # Returns the length of the data set

    def __getitem__(self, idx):
        # Get the perturbation name
        pert_name = self.pert_names_list[idx]
        # Get the corresponding index
        pert_idx = self.pert_to_idx.get(pert_name, 0)
        
        # Get feature data
        if hasattr(self.X_sparse, 'toarray'):
            # If it is a sparse matrix, convert it to an array
            feature = torch.tensor(self.X_sparse[idx].toarray().flatten(), dtype=torch.float32)
        else:
            # If it is already an array
            feature = torch.tensor(self.X_sparse[idx], dtype=torch.float32)
        
        # Return feature and perturbation index
        return {
            'feature': feature,
            'pert_idx': pert_idx,
        }

def collate_fn(batch):
    """batch function"""
    # Stack a batch of data into a tensor
    features = torch.stack([item['feature'] for item in batch])
    pert_indices = torch.tensor([item['pert_idx'] for item in batch], dtype=torch.long)
    return {
        'feature': features,
        'pert_idx': pert_indices,
    }

def fast_correlation_loss(pred, target):
    """Fast correlation loss function"""
    # Calculate the mean of predicted and target values
    pred_mean = pred.mean(dim=0, keepdim=True)
    target_mean = target.mean(dim=0, keepdim=True)
    
    # Centralization
    pred_centered = pred - pred_mean
    target_centered = target - target_mean
    
    # Calculate standard deviation
    pred_std = torch.sqrt(torch.mean(pred_centered ** 2, dim=0) + 1e-8)
    target_std = torch.sqrt(torch.mean(target_centered ** 2, dim=0) + 1e-8)
    
    # Calculate covariance
    covariance = torch.mean(pred_centered * target_centered, dim=0)
    # Calculate Pearson correlation coefficient
    correlation = covariance / (pred_std * target_std)
    
    # Returns a negative correlation coefficient (because we want to maximize correlation)
    return -torch.mean(correlation)

def efficient_contrastive_loss(embeddings, labels, temperature=0.5):
    """
    Efficient contrastive learning loss
    Samples with the same label should have similar embedding
    """
    if embeddings.shape[0] < 2:
        return torch.tensor(0.0, device=embeddings.device)
    
    # L2normalization
    embeddings = F.normalize(embeddings, p=2, dim=1)
    # Calculate similarity
    similarity = torch.mm(embeddings, embeddings.t()) / temperature
    
    # Create a label mask
    labels = labels.view(-1, 1)
    mask = torch.eq(labels, labels.t()).float()
    
    # Remove self-similarity
    mask_self = torch.eye(labels.shape[0], device=embeddings.device)
    mask = mask - mask_self
    
    if mask.sum() == 0:
        return torch.tensor(0.0, device=embeddings.device)
    
    # Calculate exponential similarity
    exp_sim = torch.exp(similarity) * (1 - mask_self)
    # Positive sample similarity
    pos_sim = (exp_sim * mask).sum(dim=1)
    # All similarities
    all_sim = exp_sim.sum(dim=1)
    
    # Calculate contrast loss
    loss = -torch.log(pos_sim / (all_sim + 1e-8) + 1e-8)
    loss = loss[mask.sum(dim=1) > 0]
    
    if len(loss) == 0:
        return torch.tensor(0.0, device=embeddings.device)
    
    return loss.mean()

def visualize_gcn_graph(adj, pert_indices, save_path, epoch):
    """Visualization GCN Graphs and adjacency matrices"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))  # create2subgraph
    
    # First subgraph: adjacency matrix
    ax1 = axes[0]
    if hasattr(adj, 'detach'):
        adj_np = adj.detach().cpu().numpy()
    elif hasattr(adj, 'cpu'):
        adj_np = adj.cpu().numpy()
    else:
        adj_np = adj
    im1 = ax1.imshow(adj_np, cmap='Blues', aspect='auto')
    ax1.set_title(f'Epoch {epoch}: Adjacency Matrix', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Cell Index')
    ax1.set_ylabel('Cell Index')
    plt.colorbar(im1, ax=ax1, shrink=0.8)
    
    # Second subgraph: Disturbance distribution
    ax2 = axes[1]
    if pert_indices is not None:
        if hasattr(pert_indices, 'detach'):
            pert_np = pert_indices.detach().cpu().numpy()
        elif hasattr(pert_indices, 'cpu'):
            pert_np = pert_indices.cpu().numpy()
        else:
            pert_np = pert_indices
        unique_perts, counts = np.unique(pert_np, return_counts=True)
        top_k = min(10, len(unique_perts))
        top_indices = np.argsort(counts)[-top_k:]
        top_perts = unique_perts[top_indices]
        top_counts = counts[top_indices]
        
        ax2.barh(range(top_k), top_counts, color='steelblue')
        ax2.set_yticks(range(top_k))
        ax2.set_yticklabels([f'Pert {p}' for p in top_perts])
        ax2.set_xlabel('Count')
        ax2.set_title(f'Epoch {epoch}: Top {top_k} Perturbations', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def visualize_adjacency_heatmap(adj, save_path, epoch):
    """Visualizing adjacency matrix heat maps"""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    if hasattr(adj, 'detach'):
        adj_np = adj.detach().cpu().numpy()
    elif hasattr(adj, 'cpu'):
        adj_np = adj.cpu().numpy()
    else:
        adj_np = adj
    
    # usematplotlibinstead ofseaborn
    im = ax.imshow(adj_np, cmap='YlGnBu', aspect='auto', interpolation='nearest')
    
    # Add color bar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Edge Weight', rotation=270, labelpad=20)
    
    ax.set_title(f'Epoch {epoch}: GCN Adjacency Heatmap', fontsize=14, fontweight='bold')
    ax.set_xlabel('Source Nodes')
    ax.set_ylabel('Target Nodes')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def visualize_similarity_distribution(adj, save_path, epoch):
    """Visualize similarity distribution"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    if hasattr(adj, 'detach'):
        adj_np = adj.detach().cpu().numpy()
    elif hasattr(adj, 'cpu'):
        adj_np = adj.cpu().numpy()
    else:
        adj_np = adj
    
    ax1 = axes[0]
    n_neighbors = (adj_np > 0).sum(axis=1)
    ax1.hist(n_neighbors, bins=30, color='teal', edgecolor='black', alpha=0.7)
    ax1.set_xlabel('Number of Neighbors')
    ax1.set_ylabel('Frequency')
    ax1.set_title(f'Epoch {epoch}: Node Degree Distribution', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[1]
    edge_weights = adj_np[adj_np > 0]
    ax2.hist(edge_weights, bins=50, color='purple', edgecolor='black', alpha=0.7)
    ax2.axvline(x=edge_weights.mean(), color='red', linestyle='--', 
                label=f'Mean: {edge_weights.mean():.3f}')
    ax2.set_xlabel('Edge Weight')
    ax2.set_ylabel('Frequency')
    ax2.set_title(f'Epoch {epoch}: Edge Weight Distribution', fontsize=12, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def train_epoch(model, dataloader, optimizer, scheduler, device, loss_weights, 
                memory_tracker, epoch, result_path, max_grad_norm=1.0, save_graph_interval=5):
    """train aepoch"""
    # Unpack DataParallel, to avoid accessing submodules/Custom method reports error
    raw_model = model.module if isinstance(model, nn.DataParallel) else model
    model.train()  # Set the model to training mode
    total_loss = 0
    mse_loss_total = 0
    contrastive_loss_total = 0
    num_batches = 0

    G_to_save = None
    pert_to_save = None

    for batch_idx, batch in enumerate(tqdm(dataloader, desc="training", leave=False)):
        X = batch['feature'].to(device)
        pert_indices = batch['pert_idx'].to(device)

        optimizer.zero_grad()

        G = raw_model.build_hypergraph_G(X, pert_indices, k=raw_model.hyper_k)

        cell_graph_emb = raw_model.hgnn_encoder(X, G)
        # Aggregate graph context
        graph_context = raw_model.aggregate_graph_context(cell_graph_emb, pert_indices)
        
        # Save graph visualization at regular intervals
        if batch_idx == 0 and epoch % save_graph_interval == 0:
            G_to_save = G.clone()
            pert_to_save = pert_indices.clone()
        
        # via master model
        out, embeddings = model(pert_indices, graph_context=graph_context, return_embedding=True)
        
        # Calculate various losses
        mse_loss = F.mse_loss(out, X)  # mean square error loss
        correlation_loss = fast_correlation_loss(out, X)  # loss of correlation
        contrastive_loss = efficient_contrastive_loss(embeddings, pert_indices)  # Contrast learning loss
        
        # L2regularization
        l2_reg = torch.tensor(0.0, device=device)
        for name, param in model.named_parameters():
            if "weight" in name and param.requires_grad:
                l2_reg += torch.norm(param)
        
        # Calculate total loss
        loss = (
            loss_weights["mse"] * mse_loss
            + loss_weights["correlation"] * correlation_loss
            + loss_weights["contrastive"] * contrastive_loss
            + loss_weights["regularization"] * l2_reg
        )
        
        # Backpropagation
        loss.backward()
        # gradient crop
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()  # Update parameters
        scheduler.step()  # Update learning rate
        
        # Cumulative losses
        total_loss += loss.item()
        mse_loss_total += mse_loss.item()
        contrastive_loss_total += contrastive_loss.item()
        num_batches += 1
        
        mem = memory_tracker.update()  # Update memory tracking
    
    # Save hypergraph visualization
    if G_to_save is not None:
        graph_path = os.path.join(result_path, f"hgnn_graphs/epoch_{epoch}")
        os.makedirs(graph_path, exist_ok=True)
        
        graph_file = os.path.join(graph_path, "hgnn_graph.png")
        visualize_gcn_graph(G_to_save, pert_to_save, graph_file, epoch)
        
        adj_heatmap_file = os.path.join(graph_path, "hypergraph_heatmap.png")
        visualize_adjacency_heatmap(G_to_save, adj_heatmap_file, epoch)
        
        dist_file = os.path.join(graph_path, "similarity_distribution.png")
        visualize_similarity_distribution(G_to_save, dist_file, epoch)
        
        print(f"  HGNN Hypergraph saved: {graph_path}")
    
    return total_loss / num_batches, mse_loss_total / num_batches, contrastive_loss_total / num_batches

def evaluate_model(model, adata, device, pert_names_list, pert_to_idx, num_samples=1000):
    """Evaluate model performance"""
    model.eval()
    
    # get log1p Mapping (saved during training)
    file_needs_log1p = getattr(adata, '_file_needs_log1p', {})
    file_paths = getattr(adata, '_file_paths', [])
    row_map = getattr(adata, '_row_map', None)
    
    # Streaming loading: only read the data required for evaluation
    if isinstance(adata, StreamingAnnData):
        X = adata.X
    elif hasattr(adata.X, 'toarray'):
        X = adata.X.toarray()
    else:
        X = np.array(adata.X)
    
    np.random.seed(42)
    sample_indices = np.random.choice(len(adata), min(num_samples, len(adata)), replace=False)
    
    all_mse = []
    all_mae = []
    all_r2 = []
    all_corr = []
    all_preds_store = []
    
    with torch.no_grad():
        for idx in tqdm(sample_indices, desc="Under evaluation"):
            true = X[idx].copy()
            
            # Decide whether to apply to real values based on sample source log1p(consistent with training)
            if row_map is not None and file_needs_log1p:
                file_idx, _ = row_map[idx]
                fp = file_paths[file_idx] if file_idx < len(file_paths) else None
                if fp and file_needs_log1p.get(fp, False):
                    true = np.log1p(true)
            
            pert_name = pert_names_list[idx]
            pert_idx = pert_to_idx.get(pert_name, 0)
            
            indices = torch.tensor([pert_idx], device=device, dtype=torch.long)
            pred = model(indices)
            pred = pred.squeeze(0).detach().cpu().numpy()
            pred = np.maximum(pred, 0)
            
            mse = np.mean((pred - true) ** 2)
            mae = np.mean(np.abs(pred - true))
            
            ss_res = np.sum((true - pred) ** 2)
            ss_tot = np.sum((true - np.mean(true)) ** 2)
            r2 = 1 - (ss_res / (ss_tot + 1e-8))
            
            if np.std(pred) > 0 and np.std(true) > 0:
                corr = np.corrcoef(pred, true)[0, 1]
            else:
                corr = 0
            
            all_mse.append(mse)
            all_mae.append(mae)
            all_r2.append(r2)
            all_corr.append(corr if not np.isnan(corr) else 0)
            all_preds_store.append(pred)
    
    metrics = {
        'MSE': np.mean(all_mse),
        'MAE': np.mean(all_mae),
        'R2': np.mean(all_r2),
        'Pearson_Correlation': np.mean(all_corr),
        'MSE_std': np.std(all_mse),
        'MAE_std': np.std(all_mae),
        'R2_std': np.std(all_r2),
        'Correlation_std': np.std(all_corr)
    }

    # ==================== Top50 Evaluation of the gene with the largest amount of change ====================
    eval_true_matrix = X[sample_indices].copy()
    if row_map is not None and file_needs_log1p:
        for i, idx in enumerate(sample_indices):
            file_idx, _ = row_map[idx]
            fp = file_paths[file_idx] if file_idx < len(file_paths) else None
            if fp and file_needs_log1p.get(fp, False):
                eval_true_matrix[i] = np.log1p(eval_true_matrix[i])
    
    gene_variances = np.var(eval_true_matrix, axis=0)
    top50_gene_indices = np.argsort(gene_variances)[::-1][:50]

    all_preds_matrix = np.stack(all_preds_store)
    top50_true = eval_true_matrix[:, top50_gene_indices]
    top50_pred = all_preds_matrix[:, top50_gene_indices]

    top50_mse = np.mean((top50_true - top50_pred) ** 2)
    top50_mae = np.mean(np.abs(top50_true - top50_pred))

    ss_res_top50 = np.sum((top50_true - top50_pred) ** 2)
    ss_tot_top50 = np.sum((top50_true - np.mean(top50_true)) ** 2)
    if ss_tot_top50 > 1e-8:
        top50_r2 = 1 - (ss_res_top50 / ss_tot_top50)
        top50_r2 = max(-1.0, min(1.0, top50_r2))
    else:
        top50_r2 = 0.0

    top50_corrs = []
    for g_idx in range(50):
        t = top50_true[:, g_idx]
        p = top50_pred[:, g_idx]
        t_std = np.std(t)
        p_std = np.std(p)
        if t_std > 1e-6 and p_std > 1e-6:
            corr_val = np.corrcoef(t, p)[0, 1]
            top50_corrs.append(corr_val if not np.isnan(corr_val) else 0.0)
        else:
            top50_corrs.append(0.0)
    top50_pearson = np.mean(top50_corrs)

    metrics.update({
        'Top50_MSE': top50_mse,
        'Top50_MAE': top50_mae,
        'Top50_R2': top50_r2,
        'Top50_Pearson': top50_pearson,
    })

    # ==================== Diragr (Directional accuracy) ====================
    eval_true_matrix_diragr = X[sample_indices]
    all_preds_matrix_diragr = np.stack(all_preds_store)
    control_mean = adata.compute_control_mean() if isinstance(adata, StreamingAnnData) else np.mean(X, axis=0)
    delta_true = eval_true_matrix_diragr - control_mean[np.newaxis, :]
    delta_pred = all_preds_matrix_diragr - control_mean[np.newaxis, :]
    sign_true = np.sign(delta_true)
    sign_pred = np.sign(delta_pred)
    diragr = np.mean(sign_true == sign_pred)
    metrics['Diragr'] = diragr

    # ==================== AUPRC (Differentially expressed gene identification) ====================
    abs_delta_true = np.abs(delta_true)
    abs_delta_pred = np.abs(delta_pred)
    threshold = np.percentile(abs_delta_true, 75)
    y_true_binary = (abs_delta_true > threshold).astype(int).flatten()
    y_score = abs_delta_pred.flatten()
    auprc_curve = None
    if y_true_binary.sum() > 0 and y_true_binary.sum() < len(y_true_binary):
        try:
            auprc = average_precision_score(y_true_binary, y_score)
            from sklearn.metrics import precision_recall_curve
            precision, recall, _ = precision_recall_curve(y_true_binary, y_score)
            auprc_curve = (precision, recall, auprc)
        except Exception:
            auprc = 0.0
    else:
        auprc = 0.0
    metrics['AUPRC'] = auprc
    metrics['_auprc_curve'] = auprc_curve
    
    return metrics

def plot_auprc_curve(train_metrics, val_metrics, save_path):
    """drawAUPRC (Precision-Recall) Graph"""
    fig, ax = plt.subplots(figsize=(8, 6))
    has_any = False
    train_curve = train_metrics.get('_auprc_curve', None) if train_metrics else None
    if train_curve is not None:
        precision, recall, auprc = train_curve
        ax.plot(recall, precision, color='#4ECDC4', linewidth=2.5,
                label=f'Train (AUPRC={auprc:.4f})')
        has_any = True
    val_curve = val_metrics.get('_auprc_curve', None) if val_metrics else None
    if val_curve is not None:
        precision, recall, auprc = val_curve
        ax.plot(recall, precision, color='#FF6B6B', linewidth=2.5, linestyle='--',
                label=f'Validation (AUPRC={auprc:.4f})')
        has_any = True
    if has_any:
        ax.set_xlabel('Recall', fontsize=14)
        ax.set_ylabel('Precision', fontsize=14)
        ax.set_title('AUPRC: Precision-Recall Curve', fontsize=14, fontweight='bold')
        ax.legend(fontsize=12, loc='best')
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
    else:
        ax.text(0.5, 0.5, 'No AUPRC curve data available',
                ha='center', va='center', fontsize=14, transform=ax.transAxes)
        ax.set_title('AUPRC Curve (No Data)', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_loss_curve(losses, mse_losses, contrastive_losses, save_path):
    """Draw a loss curve"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    ax1 = axes[0]
    ax1.plot(losses, label='Total Loss', linewidth=2, color='steelblue')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Total Training Loss', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[1]
    ax2.plot(mse_losses, label='MSE Loss', linewidth=2, color='coral')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.set_title('MSE Loss (Reconstruction)', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    ax3 = axes[2]
    ax3.plot(contrastive_losses, label='Contrastive Loss', linewidth=2, color='green')
    ax3.set_xlabel('Epoch', fontsize=12)
    ax3.set_ylabel('Loss', fontsize=12)
    ax3.set_title('Contrastive Loss (Embedding)', fontsize=14, fontweight='bold')
    ax3.legend(fontsize=11)
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Loss curve saved: {save_path}")

def plot_memory_usage(memory_history, save_path):
    """Draw memory usage curve"""
    plt.figure(figsize=(12, 6))
    plt.plot(memory_history, linewidth=1.5, color='purple')
    plt.axhline(y=max(memory_history), color='red', linestyle='--', 
                label=f'Max Memory: {max(memory_history):.1f} MB')
    plt.xlabel('Training Steps', fontsize=12)
    plt.ylabel('Memory Usage (MB)', fontsize=12)
    plt.title('Memory Usage During Training', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Memory usage curve saved: {save_path}")

def plot_metrics(metrics, save_path):
    """Draw evaluation metrics"""
    fig, ax = plt.subplots(figsize=(10, 6))
    main_metrics = ['MSE', 'MAE', 'R2', 'Pearson_Correlation']
    values = [metrics[m] for m in main_metrics]
    stds = [metrics.get(f'{m}_std', 0) for m in main_metrics]
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    
    bars = ax.bar(main_metrics, values, color=colors, edgecolor='black', linewidth=1.5)
    ax.errorbar(main_metrics, values, yerr=stds, fmt='none', color='black', capsize=5, capthick=2)
    ax.set_ylabel('Value', fontsize=12)
    ax.set_title('GCN + BioPrior + Transformer Model Metrics', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars, values):
        ax.annotate(f'{val:.4f}',
                   xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                   xytext=(0, 3),
                   textcoords="offset points",
                   ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Evaluation indicator chart saved: {save_path}")

def main():
    print("=" * 70)
    print("HGNN (Hypergraph Neural Network) + hypergraph + Transformer Model training")
    print("=" * 70)
    
    setup_cuda_environment()
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    gpu_available = torch.cuda.is_available()
    device = torch.device("cuda" if gpu_available else "cpu")
    print(f"\nUse equipment: {device}")
    if gpu_available:
        print(f"GPUModel: {torch.cuda.get_device_name(0)}")
        print(f"GPUmemory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        torch.backends.cudnn.benchmark = True
    else:
        print("warning: GPUNot available, will useCPUtraining")
    
    memory_tracker = MemoryTracker()
    memory_tracker.start()
    
    print(f"\nLoad data files (streaming loading to avoid memory overflow)...")
    GEO_DATA_PATH = os.path.join(DATA_PATH, "GEO", "")
    train_files = [
        GEO_DATA_PATH + "GSE132080.h5",
        GEO_DATA_PATH + "GSE190604.h5",
        GEO_DATA_PATH + "GSE207360.h5",
        GEO_DATA_PATH + "GSE214700.h5",
        GEO_DATA_PATH + "GSE215253.h5",
        GEO_DATA_PATH + "GSE221578_perturbseq_standardized.h5",
        GEO_DATA_PATH + "GSE227597.h5",
        GEO_DATA_PATH + "GSE236304.h5",
        GEO_DATA_PATH + "GSE241115.h5",
        GEO_DATA_PATH + "GSE244028.h5",
        GEO_DATA_PATH + "GSE267327.h5",
        GEO_DATA_PATH + "GSE290274.h5",
        GEO_DATA_PATH + "GSE301541.h5",
    ]

    existing_files = [fp for fp in train_files if os.path.exists(fp)]
    if len(existing_files) == 0:
        print("Error: No valid data file found!")
        return

    # Check if each file is required log1p Normalization (judged by value range)
    file_needs_log1p = {}
    for fp in existing_files:
        with h5py.File(fp, 'r') as f:
            X = f['X']
            sample = X[:100, ::100]
            max_val = sample.max()
            file_needs_log1p[fp] = max_val > 10
            print(f"  {fp.split('/')[-1]}: max={max_val:.1f}, need log1p={file_needs_log1p[fp]}")

    # Streaming loading: reads from disk in batches and does not load all data into memory at once
    batch_size = 64
    train_loader, val_loader, pert_names, pert_to_idx, num_genes, train_pert_names_list, val_pert_names_list = create_streaming_dataloader(
        existing_files, batch_size=batch_size
    )
    
    num_classes = num_genes
    print(f"number of genes: {num_genes}")
    print(f"Number of disturbance types: {len(pert_names)}")

    # for HGNN-TF create log1p Perceived Dataset wrapper
    class Log1pStreamingDataset:
        def __init__(self, base_dataset, file_paths, needs_log1p_map):
            self.base = base_dataset
            self.file_paths = file_paths
            self.needs_log1p = needs_log1p_map
            self._row_map = base_dataset._row_map
        
        def __len__(self):
            return len(self.base)
        
        def __getitem__(self, idx):
            item = self.base[idx]
            feature = item['feature']
            file_idx, _ = self._row_map[idx]
            fp = self.file_paths[file_idx]
            if self.needs_log1p.get(fp, False):
                feature = torch.log1p(feature)
            item['feature'] = feature
            return item
    
    train_streaming_ds = train_loader.dataset
    val_streaming_ds = val_loader.dataset
    
    train_wrapper_ds = Log1pStreamingDataset(train_streaming_ds, existing_files, file_needs_log1p)
    val_wrapper_ds = Log1pStreamingDataset(val_streaming_ds, existing_files, file_needs_log1p)
    
    # HGNN-TF use streaming_collate_fn
    from streaming_utils import streaming_collate_fn
    train_loader = DataLoader(train_wrapper_ds, batch_size=batch_size, shuffle=True, collate_fn=streaming_collate_fn, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_wrapper_ds, batch_size=batch_size, shuffle=False, collate_fn=streaming_collate_fn, num_workers=0, pin_memory=True)
    print("Selective enabled log1p normalization")

    # Create an evaluation StreamingAnnData(Use original dataset)
    train_adata = create_streaming_anndata(train_streaming_ds, train_pert_names_list)
    val_adata = create_streaming_anndata(val_streaming_ds, val_pert_names_list)
    train_adata._file_needs_log1p = file_needs_log1p
    val_adata._file_needs_log1p = file_needs_log1p
    train_adata._file_paths = existing_files
    val_adata._file_paths = existing_files

    # Set loss weight
    loss_weights = {
        "mse": 0.5,
        "correlation": 0.3,
        "contrastive": 0.2,
        "regularization": 0.1,
    }
    
    print("\nCreate model...")
    print("=" * 60)
    print("HGNN (Hypergraph Neural Network) + Transformer model")
    print("Using hypergraph convolution instead of traditional GCN, capturing higher-order cellular relationships")
    print("=" * 60)
    
    model = HGNNTransformerModel(
        num_genes=num_genes,
        num_classes=num_classes,
        pert_names=pert_names,
        d_model=128,
        nhead=4,
        num_layers=3,
        dim_feedforward=512,
        dropout=0.1,
        hyper_k=10,
        same_pert_weight=0.5,
        loss_weights=loss_weights,
    )
    model.to(device)

    # ---- Multi-GPU (DataParallel) ----
    use_data_parallel = '--data_parallel' in sys.argv
    if use_data_parallel and torch.cuda.device_count() > 1:
        print(f"[DP] Using {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)
    elif use_data_parallel:
        print("[DP] WARNING: --data_parallel set but only 1 GPU found")

    
    print(f"Number of model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Set up the optimizer and learning rate scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    
    num_epochs = 10
    total_steps = num_epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=1e-6
    )
    
    losses = []
    mse_losses = []
    contrastive_losses = []
    
    val_mse_history = []
    val_r2_history = []
    best_val_r2 = -float('inf')
    best_model_state = None
    
    print(f"\nStart training, total {num_epochs} aEpoch...")
    print("-" * 60)
    
    for epoch in range(num_epochs):
        epoch_start = time.time()
        
        avg_loss, avg_mse, avg_contrastive = train_epoch(
            model, train_loader, optimizer, scheduler, device, loss_weights,
            memory_tracker, epoch, RESULT_PATH
        )
        losses.append(avg_loss)
        mse_losses.append(avg_mse)
        contrastive_losses.append(avg_contrastive)
        
        epoch_time = time.time() - epoch_start
        memory_tracker.epoch_times.append(epoch_time)
        
        current_mem = memory_tracker.update()
        current_lr = optimizer.param_groups[0]['lr']
        
        if val_adata is not None and (epoch + 1) % 5 == 0:
            print(f"\n  Validation set evaluation...")
            val_metrics = evaluate_model(
                model, val_adata, device, 
                val_pert_names_list, pert_to_idx, 
                num_samples=200
            )
            val_mse_history.append(val_metrics['MSE'])
            val_r2_history.append(val_metrics['R2'])
            
            print(f"  Verify MSE: {val_metrics['MSE']:.6f}, R²: {val_metrics['R2']:.6f}, "
                  f"Pearson: {val_metrics['Pearson_Correlation']:.4f}")
            
            if val_metrics['R2'] > best_val_r2:
                best_val_r2 = val_metrics['R2']
                best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
                print(f"  ✓ new best verification R²: {best_val_r2:.6f}")
        
        print(f"Epoch {epoch+1}/{num_epochs}: Total Loss = {avg_loss:.6f}, MSE = {avg_mse:.6f}, "
              f"Contrastive = {avg_contrastive:.6f}, "
              f"LR = {current_lr:.2e}, Time = {epoch_time:.1f}s, Mem = {current_mem:.1f}MB")
    
    total_time = memory_tracker.get_total_time()
    
    print("\n" + "=" * 60)
    print("Training completed!")
    print("=" * 60)
    
    loss_curve_path = os.path.join(RESULT_PATH, f"loss_curve_{timestamp}.png")
    plot_loss_curve(losses, mse_losses, contrastive_losses, loss_curve_path)
    
    memory_curve_path = os.path.join(RESULT_PATH, f"memory_usage_{timestamp}.png")
    plot_memory_usage(memory_tracker.memory_history, memory_curve_path)
    
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"\nLoad the best model (Verify R² = {best_val_r2:.6f})")
    
    print("\nTraining set evaluation...")
    train_metrics = evaluate_model(model, train_adata, device, train_pert_names_list, pert_to_idx, num_samples=500)
    
    print("\nTraining set evaluation metrics:")
    print("-" * 40)
    for key, value in train_metrics.items():
        if key.startswith('_'):
            continue
        print(f"  {key}: {value:.6f}")
    
    val_final_metrics = None
    if val_adata is not None:
        print("\nValidation set evaluation...")
        val_final_metrics = evaluate_model(
            model, val_adata, device, 
            val_pert_names_list, pert_to_idx, 
            num_samples=500
        )
        
        print("\nValidation set evaluation metrics:")
        print("-" * 40)
        for key, value in val_final_metrics.items():
            if key.startswith('_'):
                continue
            print(f"  {key}: {value:.6f}")
    
    metrics_plot_path = os.path.join(RESULT_PATH, f"metrics_{timestamp}.png")
    plot_combined_metrics(train_metrics, val_final_metrics, metrics_plot_path)

    auprc_path = os.path.join(RESULT_PATH, f"auprc_curve_{timestamp}.png")
    plot_auprc_curve(train_metrics, val_final_metrics, auprc_path)
    print(f"AUPRCGraph saved: {auprc_path}")

    metrics_path = os.path.join(RESULT_PATH, f"metrics_{timestamp}.txt")
    with open(metrics_path, 'w') as f:
        f.write("HGNN + Hypergraph + Transformer Model evaluation metrics\n")
        f.write("=" * 40 + "\n")
        f.write("Training set metrics:\n")
        for key, value in train_metrics.items():
            if not key.startswith('_'):
                f.write(f"  {key}: {value}\n")
        if val_final_metrics is not None:
            f.write("\nValidation set metrics:\n")
            for key, value in val_final_metrics.items():
                if not key.startswith('_'):
                    f.write(f"  {key}: {value}\n")
        f.write(f"\nbest verification R²: {best_val_r2:.6f}\n")
    print(f"Evaluation metrics saved: {metrics_path}")
    
    model_path = os.path.join(RESULT_PATH, f"hgnn_model_{timestamp}.pt")
    torch.save({
        'model_state_dict': model.state_dict(),
        'pert_names': pert_names,
        'pert_to_idx': pert_to_idx,
        'num_genes': num_genes,
        'train_metrics': train_metrics,
        'val_metrics': val_final_metrics,
        'best_val_r2': best_val_r2,
        'losses': losses
    }, model_path)
    print(f"Model saved: {model_path}")
    
    results_csv = os.path.join(RESULT_PATH, f"results_{timestamp}.csv")
    pd.DataFrame([{
        'train_MSE': train_metrics['MSE'],
        'train_MAE': train_metrics['MAE'],
        'train_R2': train_metrics['R2'],
        'train_Pearson': train_metrics['Pearson_Correlation'],
        'train_top50_MSE': train_metrics['Top50_MSE'],
        'train_top50_MAE': train_metrics['Top50_MAE'],
        'train_top50_R2': train_metrics['Top50_R2'],
        'train_top50_Pearson': train_metrics['Top50_Pearson'],
        'train_Diragr': train_metrics['Diragr'],
        'train_AUPRC': train_metrics['AUPRC'],
        'val_MSE': val_final_metrics['MSE'] if val_final_metrics else None,
        'val_MAE': val_final_metrics['MAE'] if val_final_metrics else None,
        'val_R2': val_final_metrics['R2'] if val_final_metrics else None,
        'val_Pearson': val_final_metrics['Pearson_Correlation'] if val_final_metrics else None,
        'val_top50_MSE': val_final_metrics['Top50_MSE'] if val_final_metrics else None,
        'val_top50_MAE': val_final_metrics['Top50_MAE'] if val_final_metrics else None,
        'val_top50_R2': val_final_metrics['Top50_R2'] if val_final_metrics else None,
        'val_top50_Pearson': val_final_metrics['Top50_Pearson'] if val_final_metrics else None,
        'val_Diragr': val_final_metrics['Diragr'] if val_final_metrics else None,
        'val_AUPRC': val_final_metrics['AUPRC'] if val_final_metrics else None,
        'best_val_R2': best_val_r2,
        'num_genes': num_genes,
        'num_perts': len(pert_names),
        'num_cells_train': len(train_adata),
        'num_cells_val': len(val_adata) if val_adata is not None else 0,
    }]).to_csv(results_csv, index=False)
    print(f"resultCSVsaved: {results_csv}")
    
    training_info = {
        'timestamp': timestamp,
        'device': str(device),
        'num_genes': num_genes,
        'num_perturbations': len(pert_names),
        'batch_size': batch_size,
        'num_epochs': num_epochs,
        'model_params': sum(p.numel() for p in model.parameters()),
        'initial_loss': losses[0] if losses else 'N/A',
        'final_loss': losses[-1] if losses else 'N/A',
        'improvement': f"{((losses[0] - losses[-1]) / losses[0] * 100):.2f}%" if losses else 'N/A',
        'hyper_k': 10,
        'max_memory_mb': f"{memory_tracker.max_memory:.2f}",
        'total_training_time': memory_tracker.get_formatted_time(total_time),
        'total_training_seconds': f"{total_time:.2f}",
        'avg_epoch_time': f"{np.mean(memory_tracker.epoch_times):.2f}s",
        'best_val_r2': best_val_r2,
    }
    
    info_path = os.path.join(RESULT_PATH, f"training_info_{timestamp}.txt")
    with open(info_path, 'w') as f:
        for key, value in training_info.items():
            f.write(f"{key}: {value}\n")
    print(f"Training information saved: {info_path}")
    
    print("\n" + "=" * 60)
    print("HGNN Hypergraph Neural Network - Training completed!")
    print("-" * 60)
    print("Core features:")
    print("  • HGNN_conv: Hypergraph convolution layer (alternative traditionGCN)")
    print("  • KNNHyperedge construction: Each node is connected as a hyperedge centerKneighbor")
    print("  • Laplacian matrixG: G = D_v^(-1/2) * H * W * D_e^(-1) * H^T * D_v^(-1/2)")
    print("  • Validation set evaluation: use competition_val_template.h5ad")
    print("-" * 60)
    print(f"training statistics:")
    print(f"  Maximum memory usage: {memory_tracker.max_memory:.2f} MB")
    print(f"  total training time: {memory_tracker.get_formatted_time(total_time)}")
    print(f"  average perEpochtime: {np.mean(memory_tracker.epoch_times):.2f} seconds")
    print("=" * 60)
    print(f"All results have been saved to: {RESULT_PATH}")


def plot_combined_metrics(train_metrics, val_metrics, save_path):
    """Draw comparison indicator graphs between the training set and the validation set"""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    main_metrics = ['MSE', 'MAE', 'R2', 'Pearson_Correlation']
    x = np.arange(len(main_metrics))
    width = 0.35
    
    train_values = [train_metrics[m] for m in main_metrics]
    bars1 = ax.bar(x - width/2, train_values, width, label='Training', color='#4ECDC4', edgecolor='black')
    
    if val_metrics is not None:
        val_values = [val_metrics[m] for m in main_metrics]
        bars2 = ax.bar(x + width/2, val_values, width, label='Validation', color='#FF6B6B', edgecolor='black')
        for bar, val in zip(bars2, val_values):
            ax.annotate(f'{val:.4f}',
                       xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=10)
    
    for bar, val in zip(bars1, train_values):
        ax.annotate(f'{val:.4f}',
                   xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                   xytext=(0, 3), textcoords="offset points",
                   ha='center', va='bottom', fontsize=10)
    
    ax.set_ylabel('Value', fontsize=12)
    ax.set_title('HGNN Hypergraph Model: Training vs Validation Metrics', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(main_metrics)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Comparison indicator chart saved: {save_path}")


if __name__ == "__main__":
    main()
