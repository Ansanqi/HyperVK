# -*- coding: utf-8 -*-
"""
GCN + Transformer Model training script
Based on protoplast_tf3_gcn_transformer_simple.py model
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import anndata
import h5py
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader

# Streaming data loading
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from streaming_utils import create_streaming_dataloader, create_streaming_anndata, StreamingAnnData
from sklearn.metrics import average_precision_score

DATA_PATH = os.path.join(os.environ.get("AICELL_DATA_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")), "")
RESULT_PATH = os.path.join(os.environ.get("AICELL_RESULTS_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")), "GCN-TF", "")
os.makedirs(RESULT_PATH, exist_ok=True)


class OptimizedLossFunctions:
    @staticmethod
    def fast_correlation_loss(pred, target):
        pred_mean = pred.mean(dim=0, keepdim=True)
        target_mean = target.mean(dim=0, keepdim=True)
        pred_centered = pred - pred_mean
        target_centered = target - target_mean
        pred_std = torch.sqrt(torch.mean(pred_centered ** 2, dim=0) + 1e-8)
        target_std = torch.sqrt(torch.mean(target_centered ** 2, dim=0) + 1e-8)
        covariance = torch.mean(pred_centered * target_centered, dim=0)
        correlation = covariance / (pred_std * target_std)
        return -torch.mean(correlation)

    @staticmethod
    def efficient_contrastive_loss(embeddings, pert_indices, temperature=0.1):
        batch_size = embeddings.size(0)
        embeddings_norm = F.normalize(embeddings, p=2, dim=1)
        similarity = torch.mm(embeddings_norm, embeddings_norm.t()) / temperature
        pert_indices = pert_indices.view(-1, 1)
        labels = (pert_indices == pert_indices.t()).float()
        labels = labels * (1 - torch.eye(batch_size, device=embeddings.device))
        pos_mask = labels > 0
        if pos_mask.sum() > 0:
            pos_similarity = similarity[pos_mask]
            pos_loss = -torch.log(torch.sigmoid(pos_similarity) + 1e-8)
            contrastive_loss = pos_loss.mean()
        else:
            contrastive_loss = torch.tensor(0.0, device=embeddings.device)
        return contrastive_loss


class GraphConvolution(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x, adj):
        x = self.linear(x)
        x = torch.matmul(adj, x)
        return x


class SimpleGCNEncoder(nn.Module):
    def __init__(self, num_genes, hidden_dim, dropout=0.1):
        super().__init__()
        self.gcn1 = GraphConvolution(num_genes, hidden_dim)
        self.gcn2 = GraphConvolution(hidden_dim, hidden_dim)
        self.dropout = dropout

    def forward(self, x, adj):
        h = self.gcn1(x, adj)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.gcn2(h, adj)
        h = F.relu(h)
        return h


class GCNTransformerModel(nn.Module):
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
        gcn_k=10,
        loss_weights=None,
    ):
        super().__init__()
        self.d_model = d_model
        self.gcn_k = gcn_k
        self.pert_names = pert_names
        self.pert_to_idx = {name: idx for idx, name in enumerate(pert_names)}
        
        self.loss_weights = loss_weights or {
            "mse": 0.5,
            "correlation": 0.3,
            "contrastive": 0.2,
            "regularization": 0.1,
        }

        self.embedding = nn.Embedding(num_embeddings=len(pert_names), embedding_dim=d_model)
        self.gcn_encoder = SimpleGCNEncoder(num_genes=num_genes, hidden_dim=d_model, dropout=dropout)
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

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.02)

    def build_knn_adj(self, x, k=10):
        x_norm = F.normalize(x, p=2, dim=1)
        sim = torch.matmul(x_norm, x_norm.t())
        batch_size = sim.size(0)
        k = min(k, max(batch_size - 1, 1))
        sim.fill_diagonal_(-1e9)
        _, nn_idx = torch.topk(sim, k=k, dim=1)
        adj = torch.zeros_like(sim)
        adj.scatter_(1, nn_idx, 1.0)
        adj = torch.maximum(adj, adj.t())
        adj = adj + torch.eye(batch_size, device=x.device)
        adj = adj / (adj.sum(dim=1, keepdim=True) + 1e-8)
        return adj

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


class PerturbDataset(Dataset):
    def __init__(self, adata, pert_names_list, pert_to_idx):
        if hasattr(adata.X, 'toarray'):
            self.features = torch.tensor(adata.X.toarray(), dtype=torch.float32)
        else:
            self.features = torch.tensor(np.array(adata.X), dtype=torch.float32)
        self.pert_names_list = pert_names_list
        self.pert_to_idx = pert_to_idx

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        pert_name = self.pert_names_list[idx]
        pert_idx = self.pert_to_idx.get(pert_name, 0)
        return {
            'feature': self.features[idx],
            'pert_idx': pert_idx,
        }


def collate_fn(batch):
    features = torch.stack([item['feature'] for item in batch])
    pert_indices = torch.tensor([item['pert_idx'] for item in batch], dtype=torch.long)
    return {
        'feature': features,
        'pert_idx': pert_indices,
    }


def train_epoch(model, dataloader, optimizer, device, loss_weights):
    # Unpack DataParallel, to avoid accessing submodules/Custom method reports error
    raw_model = model.module if isinstance(model, nn.DataParallel) else model
    model.train()
    total_loss = 0
    mse_loss_total = 0
    num_batches = 0

    for batch in tqdm(dataloader, desc="training"):
        X = batch['feature'].to(device)
        pert_indices = batch['pert_idx'].to(device)

        optimizer.zero_grad()

        adj = raw_model.build_knn_adj(X, k=raw_model.gcn_k)
        cell_graph_emb = raw_model.gcn_encoder(X, adj)
        graph_context = raw_model.aggregate_graph_context(cell_graph_emb, pert_indices)
        
        out, embeddings = model(pert_indices, graph_context=graph_context, return_embedding=True)
        
        mse_loss = F.mse_loss(out, X)
        correlation_loss = OptimizedLossFunctions.fast_correlation_loss(out, X)
        contrastive_loss = OptimizedLossFunctions.efficient_contrastive_loss(embeddings, pert_indices)
        
        l2_reg = torch.tensor(0.0, device=device)
        for name, param in model.named_parameters():
            if "weight" in name and param.requires_grad:
                l2_reg += torch.norm(param)
        
        loss = (
            loss_weights["mse"] * mse_loss
            + loss_weights["correlation"] * correlation_loss
            + loss_weights["contrastive"] * contrastive_loss
            + loss_weights["regularization"] * l2_reg
        )
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        mse_loss_total += mse_loss.item()
        num_batches += 1
    
    return total_loss / num_batches, mse_loss_total / num_batches


def evaluate_model(model, adata, device, pert_names_list, pert_to_idx, num_samples=1000):
    model.eval()
    
    # get log1p Mapping (saved during training)
    file_needs_log1p = getattr(adata, '_file_needs_log1p', {})
    file_paths = getattr(adata, '_file_paths', [])
    row_map = getattr(adata, '_row_map', None)  # (file_idx, row_idx) for each sample
    
    # Streaming loading: only read the data required for evaluation
    if isinstance(adata, StreamingAnnData):
        X = adata.X  # _StreamingArray, read on demand
        # StreamingAnnData of X Still raw data, need to be based on file_needs_log1p Determine whether log1p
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
    all_preds_store = []  # Stores all predicted values fortop50analysis
    
    with torch.no_grad():
        for idx in tqdm(sample_indices, desc="Under evaluation"):
            true = X[idx].copy()  # copy Avoid modifying original data
            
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
            pred = pred.squeeze(0).cpu().numpy()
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
    # to need log1p sample application log1p(consistent with training)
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


def plot_loss_curve(losses, save_path):
    plt.figure(figsize=(10, 6))
    plt.plot(losses, label='Training Loss')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('GCN + Transformer Training Loss', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Loss curve saved: {save_path}")


def plot_metrics(metrics, save_path):
    fig, ax = plt.subplots(figsize=(10, 6))
    main_metrics = ['MSE', 'MAE', 'R2', 'Pearson_Correlation']
    values = [metrics[m] for m in main_metrics]
    stds = [metrics.get(f'{m}_std', 0) for m in main_metrics]
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']

    bars = ax.bar(main_metrics, values, color=colors, edgecolor='black', linewidth=1.5)
    ax.errorbar(main_metrics, values, yerr=stds, fmt='none', color='black', capsize=5, capthick=2)
    ax.set_ylabel('Value', fontsize=12)
    ax.set_title('GCN + Transformer Model Metrics', fontsize=14, fontweight='bold')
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


def plot_metrics_comparison(train_metrics, val_metrics, save_path):
    """Draw a comparison chart of training set and validation set indicators (align with other models)"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 6))

    main_metrics = ['MSE', 'MAE', 'R2', 'Pearson_Correlation']
    x = np.arange(len(main_metrics))
    width = 0.35

    t_vals = [train_metrics[m] for m in main_metrics]
    ax1.bar(x - width/2, t_vals, width, label='Training', color='#4ECDC4', edgecolor='black')
    if val_metrics:
        v_vals = [val_metrics[m] for m in main_metrics]
        ax1.bar(x + width/2, v_vals, width, label='Validation', color='#FF6B6B', edgecolor='black')

    ax1.set_ylabel('Value')
    ax1.set_title('GCN+Transformer: Overall Metrics', fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(main_metrics)
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')

    top50_keys = ['Top50_MSE', 'Top50_MAE', 'Top50_R2', 'Top50_Pearson']
    x2 = np.arange(len(top50_keys))
    t50_vals = [train_metrics[m] for m in top50_keys]
    ax2.bar(x2 - width/2, t50_vals, width, label='Training', color='#4ECDC4', edgecolor='black')
    if val_metrics:
        v50_vals = [val_metrics[m] for m in top50_keys]
        ax2.bar(x2 + width/2, v50_vals, width, label='Validation', color='#FF6B6B', edgecolor='black')

    ax2.set_ylabel('Value')
    ax2.set_title('Top50 Gene index with the largest amount of change', fontweight='bold')
    ax2.set_xticks(x2)
    ax2.set_xticklabels(['MSE', 'MAE', 'R2', 'Pearson'])
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Indicator comparison chart has been saved: {save_path}")


def plot_metrics_original(metrics, save_path):
    fig, ax = plt.subplots(figsize=(10, 6))
    main_metrics = ['MSE', 'MAE', 'R2', 'Pearson_Correlation']
    values = [metrics[m] for m in main_metrics]
    stds = [metrics.get(f'{m}_std', 0) for m in main_metrics]
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    
    bars = ax.bar(main_metrics, values, color=colors, edgecolor='black', linewidth=1.5)
    ax.errorbar(main_metrics, values, yerr=stds, fmt='none', color='black', capsize=5, capthick=2)
    ax.set_ylabel('Value', fontsize=12)
    ax.set_title('GCN + Transformer Model Metrics', fontsize=14, fontweight='bold')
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
    print("=" * 60)
    print("GCN + Transformer Model training")
    print("=" * 60)
    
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
    
    print("\nLoad data files (streaming loading to avoid memory overflow)...")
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
    # replogle Already log1p normalized(Value range ~0-3.4), no need to do it again
    # K562/rpe1 is original counts(Value range ~0-94), need log1p
    file_needs_log1p = {}
    for fp in existing_files:
        with h5py.File(fp, 'r') as f:
            X = f['X']
            sample = X[:100, ::100]  # Sampling detection value range
            max_val = sample.max()
            file_needs_log1p[fp] = max_val > 10
            print(f"  {fp.split('/')[-1]}: max={max_val:.1f}, need log1p={file_needs_log1p[fp]}")

    # Streaming loading: reads from disk in batches and does not load all data into memory at once
    batch_size = 128
    train_loader, val_loader, pert_names, pert_to_idx, num_genes, train_pert_names_list, val_pert_names_list = create_streaming_dataloader(
        existing_files, batch_size=batch_size
    )
    
    num_classes = num_genes
    print(f"number of genes: {num_genes}")
    print(f"Number of disturbance types: {len(pert_names)}")

    # for GCN-TF create log1p Perceived Dataset wrapper(Apply only to files requiring normalization log1p)
    class Log1pAwareStreamingDataset:
        """Determine whether it is necessary based on the source of the document log1p normalization"""
        def __init__(self, base_dataset, file_paths, needs_log1p_map):
            self.base = base_dataset
            self.file_paths = file_paths
            self.needs_log1p = needs_log1p_map
            self.file_meta = base_dataset.file_meta
            self.common_genes = base_dataset.common_genes
            self.n_genes = base_dataset.n_genes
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
    
    train_log1p_ds = Log1pAwareStreamingDataset(train_streaming_ds, existing_files, file_needs_log1p)
    val_log1p_ds = Log1pAwareStreamingDataset(val_streaming_ds, existing_files, file_needs_log1p)
    
    train_loader = DataLoader(train_log1p_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_log1p_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0, pin_memory=True)
    print("Selective enabled log1p normalized (counts Data application, normalized data skipped)")

    # Create an evaluation StreamingAnnData
    train_adata = create_streaming_anndata(train_streaming_ds, train_pert_names_list)
    val_adata = create_streaming_anndata(val_streaming_ds, val_pert_names_list)
    # Save the map for use by the evaluation function
    train_adata._file_needs_log1p = file_needs_log1p
    val_adata._file_needs_log1p = file_needs_log1p
    train_adata._file_paths = existing_files
    val_adata._file_paths = existing_files

    loss_weights = {
        "mse": 0.5,
        "correlation": 0.3,
        "contrastive": 0.2,
        "regularization": 0.1,
    }
    
    print("\nCreate model...")
    model = GCNTransformerModel(
        num_genes=num_genes,
        num_classes=num_classes,
        pert_names=pert_names,
        d_model=128,
        nhead=4,
        num_layers=3,
        dim_feedforward=512,
        dropout=0.1,
        gcn_k=10,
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
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    
    num_epochs = 10
    losses = []
    mse_losses = []
    
    print(f"\nStart training, total {num_epochs} aEpoch...")
    print("-" * 60)
    
    for epoch in range(num_epochs):
        avg_loss, avg_mse = train_epoch(model, train_loader, optimizer, device, loss_weights)
        losses.append(avg_loss)
        mse_losses.append(avg_mse)
        print(f"Epoch {epoch+1}/{num_epochs}: Total Loss = {avg_loss:.6f}, MSE = {avg_mse:.6f}")
    
    print("\n" + "=" * 60)
    print("Training completed!")
    print("=" * 60)
    
    loss_curve_path = os.path.join(RESULT_PATH, f"loss_curve_{timestamp}.png")
    plot_loss_curve(losses, loss_curve_path)

    # ==================== Evaluate training and validation sets separately (align other models) ====================
    print("\nEvaluate the training set...")
    train_metrics = evaluate_model(model, train_adata, device, train_pert_names_list, pert_to_idx, num_samples=500)

    print("\nEvaluate validation set...")
    val_metrics = evaluate_model(model, val_adata, device, val_pert_names_list, pert_to_idx, num_samples=500)

    print("\nTraining set evaluation metrics:")
    print("-" * 40)
    for key, value in train_metrics.items():
        if key.startswith('_'):
            continue
        print(f"  {key}: {value:.6f}")

    print("\nValidation set evaluation metrics:")
    print("-" * 40)
    for key, value in val_metrics.items():
        if key.startswith('_'):
            continue
        print(f"  {key}: {value:.6f}")

    metrics_plot_path = os.path.join(RESULT_PATH, f"metrics_{timestamp}.png")
    plot_metrics_comparison(train_metrics, val_metrics, metrics_plot_path)

    auprc_path = os.path.join(RESULT_PATH, f"auprc_curve_{timestamp}.png")
    plot_auprc_curve(train_metrics, val_metrics, auprc_path)
    print(f"AUPRCGraph saved: {auprc_path}")

    # ==================== Save the complete indicator to CSV(align other models) ====================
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
        'val_MSE': val_metrics['MSE'],
        'val_MAE': val_metrics['MAE'],
        'val_R2': val_metrics['R2'],
        'val_Pearson': val_metrics['Pearson_Correlation'],
        'val_top50_MSE': val_metrics['Top50_MSE'],
        'val_top50_MAE': val_metrics['Top50_MAE'],
        'val_top50_R2': val_metrics['Top50_R2'],
        'val_top50_Pearson': val_metrics['Top50_Pearson'],
        'val_Diragr': val_metrics['Diragr'],
        'val_AUPRC': val_metrics['AUPRC'],
        'num_genes': num_genes,
        'num_perts': len(pert_names),
        'num_cells_train': train_adata.n_obs,
        'num_cells_val': val_adata.n_obs,
        'timestamp': timestamp,
    }]).to_csv(results_csv, index=False)
    print(f"result CSV saved: {results_csv}")

    metrics_path = os.path.join(RESULT_PATH, f"metrics_{timestamp}.txt")
    with open(metrics_path, 'w') as f:
        f.write("GCN + Transformer Model evaluation metrics\n")
        f.write("=" * 40 + "\n")
        f.write("\nTraining set metrics:\n")
        for key, value in train_metrics.items():
            if key.startswith('_'):
                continue
            f.write(f"{key}: {value}\n")
        f.write("\nValidation set metrics:\n")
        for key, value in val_metrics.items():
            if key.startswith('_'):
                continue
            f.write(f"{key}: {value}\n")
    print(f"Evaluation metrics saved: {metrics_path}")

    model_path = os.path.join(RESULT_PATH, f"model_final_{timestamp}.pt")
    torch.save({
        'model_state_dict': model.state_dict(),
        'pert_names': pert_names,
        'num_genes': num_genes,
        'train_metrics': train_metrics,
        'val_metrics': val_metrics,
        'losses': losses
    }, model_path)
    print(f"Model saved: {model_path}")
    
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
    }
    
    info_path = os.path.join(RESULT_PATH, f"training_info_{timestamp}.txt")
    with open(info_path, 'w') as f:
        for key, value in training_info.items():
            f.write(f"{key}: {value}\n")
    print(f"Training information saved: {info_path}")
    
    print("\n" + "=" * 60)
    print("Training and evaluation completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
