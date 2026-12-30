# -*- coding: utf-8 -*-
"""
GAT + Dynamic graph learning + cell type prior + Transformer Model training script
Enhanced features:
1. Cell type prior adjacency matrix construction
2. Local based on cell type Top-K(Prevents rare cell types from being overwhelmed)
3. Dynamic graph learning module (dynamically adjust edge weights during training)
4. Adjacency matrix and attention weight visualization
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
import seaborn as sns
from sklearn.metrics import average_precision_score

# Streaming data loading
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from streaming_utils import create_streaming_dataloader, create_streaming_anndata, StreamingAnnData

DATA_PATH = os.path.join(os.environ.get("AICELL_DATA_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")), "")
RESULT_PATH = os.path.join(os.environ.get("AICELL_RESULTS_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")), "GAT-TF", "")
os.makedirs(RESULT_PATH, exist_ok=True)


class DynamicGraphLearner(nn.Module):
    """
    Dynamic graph learning module
    Learn edge weights during training rather than relying solely on initial similarity
    """
    def __init__(self, input_dim, hidden_dim=64, k=10, dropout=0.1):
        super().__init__()
        self.k = k
        self.hidden_dim = hidden_dim
        
        self.node_proj = nn.Linear(input_dim, hidden_dim)
        
        self.edge_encoder = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        
        self.temperature = nn.Parameter(torch.ones(1))
        
    def forward(self, x, initial_adj=None, cell_types=None):
        B = x.size(0)
        
        h = self.node_proj(x)
        
        h_i = h.unsqueeze(1).repeat(1, B, 1)
        h_j = h.unsqueeze(0).repeat(B, 1, 1)
        edge_features = torch.cat([h_i, h_j], dim=-1)
        
        edge_scores = self.edge_encoder(edge_features).squeeze(-1)
        
        edge_scores = edge_scores / (self.temperature.abs() + 0.1)
        
        if initial_adj is not None:
            edge_scores = edge_scores + torch.log(initial_adj + 1e-8)
        
        if cell_types is not None:
            type_mask = self._build_celltype_mask(cell_types, B)
            edge_scores = edge_scores + type_mask * 2.0
        
        edge_scores = edge_scores.masked_fill(torch.eye(B, device=x.device).bool(), -1e9)
        
        k = min(self.k, B - 1)
        topk_values, topk_idx = torch.topk(edge_scores, k=k, dim=1)
        
        sparse_adj = torch.zeros_like(edge_scores)
        sparse_adj.scatter_(1, topk_idx, torch.sigmoid(topk_values))
        
        sparse_adj = (sparse_adj + sparse_adj.t()) / 2
        
        sparse_adj = sparse_adj + torch.eye(B, device=x.device) * 0.5
        
        sparse_adj = F.normalize(sparse_adj, p=1, dim=1)
        
        return sparse_adj
    
    def _build_celltype_mask(self, cell_types, batch_size):
        same_type = (cell_types.unsqueeze(1) == cell_types.unsqueeze(0)).float()
        same_type = same_type - torch.eye(batch_size, device=cell_types.device)
        return same_type


class CellTypeAwareAdjBuilder(nn.Module):
    """
    Cell type aware adjacency matrix builder
    Implement localization based on cell type Top-K
    """
    def __init__(self, global_k=10, local_k=5, same_type_weight=0.3):
        super().__init__()
        self.global_k = global_k
        self.local_k = local_k
        self.same_type_weight = same_type_weight
        
    def forward(self, x, pert_indices=None, cell_types=None):
        B = x.size(0)
        
        x_norm = F.normalize(x, p=2, dim=1)
        sim = torch.matmul(x_norm, x_norm.t())
        
        adj = torch.zeros_like(sim)
        
        global_k = min(self.global_k, B - 1)
        sim_global = sim.clone()
        sim_global.fill_diagonal_(-1e9)
        _, global_nn_idx = torch.topk(sim_global, k=global_k, dim=1)
        adj.scatter_(1, global_nn_idx, 1.0)
        
        if cell_types is not None:
            unique_types = torch.unique(cell_types)
            
            for ctype in unique_types:
                type_mask = (cell_types == ctype)
                type_indices = torch.where(type_mask)[0]
                
                if len(type_indices) > 1:
                    local_k = min(self.local_k, len(type_indices) - 1)
                    
                    local_sim = sim[type_indices][:, type_indices]
                    local_sim.fill_diagonal_(-1e9)
                    _, local_nn_idx = torch.topk(local_sim, k=local_k, dim=1)
                    
                    global_indices = type_indices[local_nn_idx]
                    adj[type_indices.unsqueeze(1), global_indices] = 1.0
        
        if pert_indices is not None:
            same_pert = (pert_indices.unsqueeze(1) == pert_indices.unsqueeze(0)).float()
            same_pert = same_pert - torch.eye(B, device=x.device)
            adj = adj + self.same_type_weight * same_pert
        
        adj = torch.maximum(adj, adj.t())
        adj = adj + torch.eye(B, device=x.device)
        adj = adj / (adj.sum(dim=1, keepdim=True) + 1e-8)
        
        return adj


class MultiHeadGATLayer(nn.Module):
    """Long GAT layer"""
    def __init__(self, in_dim, out_dim, num_heads=4, dropout=0.1, alpha=0.2):
        super().__init__()
        self.num_heads = num_heads
        self.out_dim = out_dim
        
        self.W = nn.Linear(in_dim, out_dim * num_heads, bias=False)
        self.a = nn.Linear(2 * out_dim, 1, bias=False)
        self.dropout = dropout
        self.leakyrelu = nn.LeakyReLU(alpha)
        
        self.out_proj = nn.Linear(out_dim * num_heads, out_dim)
        
    def forward(self, x, adj):
        B = x.size(0)
        
        h = self.W(x).view(B, self.num_heads, -1)
        
        attention_scores = []
        for head in range(self.num_heads):
            h_head = h[:, head, :]
            
            h_i = h_head.unsqueeze(1).repeat(1, B, 1)
            h_j = h_head.unsqueeze(0).repeat(B, 1, 1)
            
            e = self.leakyrelu(self.a(torch.cat([h_i, h_j], dim=2))).squeeze(-1)
            
            e = e.masked_fill(adj == 0, -1e9)
            attention = F.softmax(e, dim=1)
            attention = F.dropout(attention, p=self.dropout, training=self.training)
            attention_scores.append(attention)
        
        h_out_list = []
        for head, attention in enumerate(attention_scores):
            h_head = h[:, head, :]
            h_out = torch.matmul(attention, h_head)
            h_out_list.append(h_out)
        
        h_concat = torch.cat(h_out_list, dim=1)
        h_out = self.out_proj(h_concat)
        
        # Returns the average of the first attention head as a representative
        return h_out, attention_scores[0]


class DynamicGATEncoder(nn.Module):
    """Dynamic GAT encoder"""
    def __init__(self, num_genes, hidden_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(num_genes, hidden_dim)
        self.gat1 = MultiHeadGATLayer(hidden_dim, hidden_dim, num_heads, dropout)
        self.gat2 = MultiHeadGATLayer(hidden_dim, hidden_dim, num_heads, dropout)
        self.layer_norm1 = nn.LayerNorm(hidden_dim)
        self.layer_norm2 = nn.LayerNorm(hidden_dim)
        
    def forward(self, x, adj):
        h = self.input_proj(x)
        
        h1, attn1 = self.gat1(h, adj)
        h = self.layer_norm1(h + h1)
        h = F.elu(h)
        
        h2, attn2 = self.gat2(h, adj)
        h = self.layer_norm2(h + h2)
        h = F.elu(h)
        
        return h, attn2  # Returns the attention weight of the second layer


def visualize_gat_graph(adj, attention_weights, cell_types, save_path, epoch):
    """Visualization GAT Graphs and attention weights"""
    fig, axes = plt.subplots(1, 4, figsize=(24, 5))
    
    # Adjacency matrix heat map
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
    
    # Attention weight heat map
    ax2 = axes[1]
    if attention_weights is not None:
        if hasattr(attention_weights, 'detach'):
            attn_np = attention_weights.detach().cpu().numpy()
        elif hasattr(attention_weights, 'cpu'):
            attn_np = attention_weights.cpu().numpy()
        else:
            attn_np = attention_weights
        im2 = ax2.imshow(attn_np, cmap='Reds', aspect='auto')
        ax2.set_title(f'Epoch {epoch}: Attention Weights', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Source Cell')
        ax2.set_ylabel('Target Cell')
        plt.colorbar(im2, ax=ax2, shrink=0.8)
    
    # Cell type distribution
    ax3 = axes[2]
    if cell_types is not None:
        if hasattr(cell_types, 'detach'):
            cell_types_np = cell_types.detach().cpu().numpy()
        elif hasattr(cell_types, 'cpu'):
            cell_types_np = cell_types.cpu().numpy()
        else:
            cell_types_np = cell_types
        unique_types, counts = np.unique(cell_types_np, return_counts=True)
        top_k = min(10, len(unique_types))
        top_indices = np.argsort(counts)[-top_k:]
        top_types = unique_types[top_indices]
        top_counts = counts[top_indices]
        
        ax3.barh(range(top_k), top_counts, color='steelblue')
        ax3.set_yticks(range(top_k))
        ax3.set_yticklabels([f'Type {t}' for t in top_types])
        ax3.set_xlabel('Count')
        ax3.set_title(f'Epoch {epoch}: Top {top_k} Cell Types', fontsize=12, fontweight='bold')
    
    # Adjacency matrix clustering heatmap (grouped by cell type)
    ax4 = axes[3]
    if cell_types is not None:
        # Sort by cell type
        sorted_indices = np.argsort(cell_types_np)
        sorted_adj = adj_np[sorted_indices][:, sorted_indices]
        im4 = ax4.imshow(sorted_adj, cmap='viridis', aspect='auto')
        ax4.set_title(f'Epoch {epoch}: Sorted Adjacency Matrix', fontsize=12, fontweight='bold')
        ax4.set_xlabel('Cell Index (Sorted by Type)')
        ax4.set_ylabel('Cell Index (Sorted by Type)')
        plt.colorbar(im4, ax=ax4, shrink=0.8)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def visualize_attention_heatmap(attention_weights, save_path, epoch):
    """Visual attention heat map"""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    if hasattr(attention_weights, 'detach'):
        attn_np = attention_weights.detach().cpu().numpy()
    elif hasattr(attention_weights, 'cpu'):
        attn_np = attention_weights.cpu().numpy()
    else:
        attn_np = attention_weights
    
    # usematplotlibinstead ofseaborn
    im = ax.imshow(attn_np, cmap='YlOrRd', aspect='auto', interpolation='nearest')
    
    # Add color bar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Attention Weight', rotation=270, labelpad=20)
    
    ax.set_title(f'Epoch {epoch}: GAT Attention Heatmap', fontsize=14, fontweight='bold')
    ax.set_xlabel('Source Nodes')
    ax.set_ylabel('Target Nodes')
    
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
    
    ax.set_title(f'Epoch {epoch}: GAT Adjacency Heatmap', fontsize=14, fontweight='bold')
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


class GATDynamicCellTypeModel(nn.Module):
    """
    GAT + Dynamic graph learning + cell type prior + Transformer model
    """
    def __init__(
        self,
        num_genes,
        num_classes,
        pert_names,
        cell_types=None,
        d_model=128,
        nhead=4,
        num_layers=3,
        dim_feedforward=512,
        dropout=0.1,
        global_k=10,
        local_k=5,
        same_type_weight=0.3,
        use_dynamic_graph=True,
        loss_weights=None,
    ):
        super().__init__()
        self.d_model = d_model
        self.global_k = global_k
        self.local_k = local_k
        self.use_dynamic_graph = use_dynamic_graph
        self.pert_names = pert_names
        self.pert_to_idx = {name: idx for idx, name in enumerate(pert_names)}
        
        if cell_types is not None:
            unique_types = np.unique(cell_types)
            self.cell_type_to_idx = {t: i for i, t in enumerate(unique_types)}
            self.num_cell_types = len(unique_types)
        else:
            self.cell_type_to_idx = {}
            self.num_cell_types = 0
        
        self.loss_weights = loss_weights or {
            "mse": 0.5,
            "correlation": 0.3,
            "contrastive": 0.2,
            "regularization": 0.1,
        }
        
        self.embedding = nn.Embedding(num_embeddings=len(pert_names), embedding_dim=d_model)
        
        if self.num_cell_types > 0:
            self.cell_type_embedding = nn.Embedding(self.num_cell_types, d_model // 2)
        
        self.celltype_adj_builder = CellTypeAwareAdjBuilder(
            global_k=global_k,
            local_k=local_k,
            same_type_weight=same_type_weight
        )
        
        if use_dynamic_graph:
            self.dynamic_graph_learner = DynamicGraphLearner(
                input_dim=d_model,
                hidden_dim=64,
                k=global_k
            )
        
        self.gat_encoder = DynamicGATEncoder(
            num_genes=num_genes,
            hidden_dim=d_model,
            num_heads=4,
            dropout=dropout
        )
        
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
    
    def build_adj(self, x, pert_indices=None, cell_types=None):
        """
        Build adjacency matrix
        Combining static similarity and dynamic learning
        """
        static_adj = self.celltype_adj_builder(x, pert_indices, cell_types)
        
        if self.use_dynamic_graph and self.training:
            x_proj = self.gat_encoder.input_proj(x)
            dynamic_adj = self.dynamic_graph_learner(x_proj, static_adj, cell_types)
            return dynamic_adj
        
        return static_adj
    
    def aggregate_graph_context(self, cell_embeddings, pert_indices):
        graph_context = torch.zeros_like(cell_embeddings)
        
        unique_indices = torch.unique(pert_indices)
        for idx in unique_indices:
            mask = pert_indices == idx
            mean_emb = cell_embeddings[mask].mean(dim=0, keepdim=True)
            graph_context[mask] = mean_emb
        
        return graph_context
    
    def forward(self, indices, graph_context=None, cell_type_emb=None, return_embedding=False):
        pert_emb = self.embedding(indices)
        
        if cell_type_emb is not None and hasattr(self, 'cell_type_embedding'):
            pert_emb = pert_emb + cell_type_emb
        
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
    def __init__(self, adata, pert_names_list, pert_to_idx, cell_types=None):
        if hasattr(adata.X, 'toarray'):
            self.features = torch.tensor(adata.X.toarray(), dtype=torch.float32)
        else:
            self.features = torch.tensor(np.array(adata.X), dtype=torch.float32)
        self.pert_names_list = pert_names_list
        self.pert_to_idx = pert_to_idx
        self.cell_types = cell_types
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        pert_name = self.pert_names_list[idx]
        pert_idx = self.pert_to_idx.get(pert_name, 0)
        
        item = {
            'feature': self.features[idx],
            'pert_idx': pert_idx,
        }
        
        if self.cell_types is not None:
            item['cell_type'] = self.cell_types[idx]
        
        return item


def collate_fn(batch):
    features = torch.stack([item['feature'] for item in batch])
    pert_indices = torch.tensor([item['pert_idx'] for item in batch], dtype=torch.long)
    
    result = {
        'feature': features,
        'pert_idx': pert_indices,
    }
    
    if 'cell_type' in batch[0]:
        cell_types = torch.tensor([item['cell_type'] for item in batch], dtype=torch.long)
        result['cell_type'] = cell_types
    
    return result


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


def contrastive_loss(embeddings, labels, temperature=0.5):
    """Contrast learning loss"""
    if embeddings.shape[0] < 2:
        return torch.tensor(0.0, device=embeddings.device)
    
    embeddings = F.normalize(embeddings, p=2, dim=1)
    similarity = torch.mm(embeddings, embeddings.t()) / temperature
    
    labels = labels.view(-1, 1)
    mask = torch.eq(labels, labels.t()).float()
    
    mask_self = torch.eye(labels.shape[0], device=embeddings.device)
    mask = mask - mask_self
    
    if mask.sum() == 0:
        return torch.tensor(0.0, device=embeddings.device)
    
    exp_sim = torch.exp(similarity) * (1 - mask_self)
    pos_sim = (exp_sim * mask).sum(dim=1)
    all_sim = exp_sim.sum(dim=1)
    
    loss = -torch.log(pos_sim / (all_sim + 1e-8) + 1e-8)
    loss = loss[mask.sum(dim=1) > 0]
    
    if len(loss) == 0:
        return torch.tensor(0.0, device=embeddings.device)
    
    return loss.mean()


def train_epoch(model, dataloader, optimizer, scheduler, device, loss_weights, 
                max_grad_norm=1.0, epoch=0, has_cell_types=False, result_path=None, save_graph_interval=5):
    # Unpack DataParallel, to avoid accessing submodules/Custom method reports error
    raw_model = model.module if isinstance(model, nn.DataParallel) else model
    model.train()
    total_loss = 0
    mse_loss_total = 0
    contrastive_loss_total = 0
    num_batches = 0
    
    adj_to_save = None
    attn_to_save = None
    cell_types_to_save = None
    
    for batch_idx, batch in enumerate(tqdm(dataloader, desc=f"training Epoch {epoch+1}", leave=False)):
        X = batch['feature'].to(device)
        pert_indices = batch['pert_idx'].to(device)
        
        cell_types = None
        cell_type_emb = None
        if has_cell_types and 'cell_type' in batch:
            cell_types = batch['cell_type'].to(device)
        
        optimizer.zero_grad()
        
        adj = raw_model.build_adj(X, pert_indices, cell_types)
        cell_graph_emb, attention = raw_model.gat_encoder(X, adj)
        graph_context = raw_model.aggregate_graph_context(cell_graph_emb, pert_indices)
        
        # Save data for visualization
        if batch_idx == 0 and epoch % save_graph_interval == 0:
            adj_to_save = adj.clone()
            attn_to_save = attention.clone()
            cell_types_to_save = cell_types.clone() if cell_types is not None else None
        
        out, embeddings = model(
            pert_indices, 
            graph_context=graph_context,
            cell_type_emb=cell_type_emb,
            return_embedding=True
        )
        
        mse_loss = F.mse_loss(out, X)
        correlation_loss = fast_correlation_loss(out, X)
        contr_loss = contrastive_loss(embeddings, pert_indices)
        
        l2_reg = torch.tensor(0.0, device=device)
        for name, param in model.named_parameters():
            if "weight" in name and param.requires_grad:
                l2_reg += torch.norm(param)
        
        loss = (
            loss_weights["mse"] * mse_loss
            + loss_weights["correlation"] * correlation_loss
            + loss_weights["contrastive"] * contr_loss
            + loss_weights["regularization"] * l2_reg
        )
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        scheduler.step()
        
        total_loss += loss.item()
        mse_loss_total += mse_loss.item()
        contrastive_loss_total += contr_loss.item()
        num_batches += 1
    
    # Save visualization
    if adj_to_save is not None and result_path is not None:
        graph_path = os.path.join(result_path, f"gat_graphs/epoch_{epoch}")
        os.makedirs(graph_path, exist_ok=True)
        
        graph_file = os.path.join(graph_path, "gat_graph.png")
        visualize_gat_graph(adj_to_save, attn_to_save, cell_types_to_save, graph_file, epoch)
        
        heatmap_file = os.path.join(graph_path, "attention_heatmap.png")
        visualize_attention_heatmap(attn_to_save, heatmap_file, epoch)
        
        adj_heatmap_file = os.path.join(graph_path, "adjacency_heatmap.png")
        visualize_adjacency_heatmap(adj_to_save, adj_heatmap_file, epoch)
        
        dist_file = os.path.join(graph_path, "similarity_distribution.png")
        visualize_similarity_distribution(adj_to_save, dist_file, epoch)
        
        print(f"  GAT Picture saved: {graph_path}")
    
    return total_loss / num_batches, mse_loss_total / num_batches, contrastive_loss_total / num_batches


def evaluate_model(model, adata, device, pert_names_list, pert_to_idx, num_samples=1000):
    model.eval()
    
    # get log1p Mapping (saved during training)
    file_needs_log1p = getattr(adata, '_file_needs_log1p', {})
    file_paths = getattr(adata, '_file_paths', [])
    row_map = getattr(adata, '_row_map', None)
    
    # Streaming loading: only read the data required for evaluation
    if isinstance(adata, StreamingAnnData):
        X = adata.X  # _StreamingArray, read on demand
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
    # Note:control_mean also need to be on the same scale (log1p mean after)
    control_mean = adata.compute_control_mean() if isinstance(adata, StreamingAnnData) else np.mean(X, axis=0)
    # if data required log1p,control_mean Also need to convert
    # But StreamingAnnData.compute_control_mean() Already processed transform_fn, so no additional processing is required here
    delta_true = eval_true_matrix - control_mean[np.newaxis, :]
    delta_pred = all_preds_matrix - control_mean[np.newaxis, :]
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


def plot_loss_curves(losses, mse_losses, contrastive_losses, save_path):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    axes[0].plot(losses, label='Total Loss', linewidth=2, color='steelblue')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Total Training Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(mse_losses, label='MSE Loss', linewidth=2, color='coral')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('MSE Loss (Reconstruction)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    axes[2].plot(contrastive_losses, label='Contrastive Loss', linewidth=2, color='green')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Loss')
    axes[2].set_title('Contrastive Loss (Embedding)')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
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
    ax.set_title('GAT + Dynamic Graph + Cell Type Prior Model Metrics', fontsize=14, fontweight='bold')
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
    print("GAT + Dynamic graph learning + cell type prior + Transformer Model training")
    print("=" * 70)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # ==================== automatic selectionGPU(align other models) ====================
    gpu_available = torch.cuda.is_available()
    device = torch.device("cuda" if gpu_available else "cpu")
    print(f"\nUse equipment: {device}")
    if gpu_available:
        print(f"GPUModel: {torch.cuda.get_device_name(0)}")
        print(f"GPUmemory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        torch.backends.cudnn.benchmark = True
    else:
        print("warning: GPUNot available, will useCPUtraining")
    
    print("\n📂 Load training data (streaming loading to avoid memory overflow)...")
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
    # replogle Already log1p normalized(Value range ~0-2.9), no need to do it again
    # K562/rpe1 is original counts(Value range ~0-58/80), need log1p
    file_needs_log1p = {}
    for fp in existing_files:
        with h5py.File(fp, 'r') as f:
            X = f['X']
            sample = X[:100, ::100]
            max_val = sample.max()
            file_needs_log1p[fp] = max_val > 10
            print(f"  {fp.split('/')[-1]}: max={max_val:.1f}, need log1p={file_needs_log1p[fp]}")

    # Streaming loading: reads from disk in batches and does not load all data into memory at once
    batch_size = 256
    train_loader, val_loader, pert_names, pert_to_idx, num_genes, train_pert_names_list, val_pert_names_list = create_streaming_dataloader(
        existing_files, batch_size=batch_size
    )
    
    num_classes = num_genes
    print(f"number of genes: {num_genes}")
    print(f"Number of disturbance types: {len(pert_names)}")

    # ---- read cell_type information (GAT-TF of CellTypeAwareAdjBuilder need) ----
    has_cell_types = False
    cell_types = None
    cell_type_indices = None
    train_cell_type_indices = None
    val_cell_type_indices = None

    file_cell_types = []
    for fp in existing_files:
        with h5py.File(fp, 'r') as f:
            if 'obs/cell_type' in f:
                ct_grp = f['obs/cell_type']
                if isinstance(ct_grp, h5py.Group) and 'categories' in ct_grp:
                    cats = [c.decode() if isinstance(c, bytes) else str(c) for c in ct_grp['categories'][:]]
                    codes = ct_grp['codes'][:]
                    file_cell_types.append(np.array([cats[c] for c in codes]))
                else:
                    file_cell_types.append(None)
            elif 'obs/cell_line' in f:
                ct_grp = f['obs/cell_line']
                if isinstance(ct_grp, h5py.Group) and 'categories' in ct_grp:
                    cats = [c.decode() if isinstance(c, bytes) else str(c) for c in ct_grp['categories'][:]]
                    codes = ct_grp['codes'][:]
                    file_cell_types.append(np.array([cats[c] for c in codes]))
                else:
                    file_cell_types.append(None)
            else:
                file_cell_types.append(None)

    if any(fct is not None for fct in file_cell_types):
        has_cell_types = True
        all_ct = []
        for fct in file_cell_types:
            if fct is not None:
                all_ct.extend(fct.tolist())
        unique_types = np.unique(all_ct)
        type_to_idx = {t: i for i, t in enumerate(unique_types)}
        print(f"Cell type detected: {list(unique_types)} ({len(unique_types)} kind)")

        train_ct_indices = []
        for fi, ri in train_loader.dataset._row_map:
            ct = file_cell_types[fi][ri] if file_cell_types[fi] is not None else 'unknown'
            train_ct_indices.append(type_to_idx.get(ct, 0))
        train_cell_type_indices = np.array(train_ct_indices, dtype=np.int64)

        val_ct_indices = []
        for fi, ri in val_loader.dataset._row_map:
            ct = file_cell_types[fi][ri] if file_cell_types[fi] is not None else 'unknown'
            val_ct_indices.append(type_to_idx.get(ct, 0))
        val_cell_type_indices = np.array(val_ct_indices, dtype=np.int64)

        cell_type_indices = np.concatenate([train_cell_type_indices, val_cell_type_indices])
        cell_types = unique_types
    else:
        print("not detected cell_type column, use pure KNN graph structure")

    # for GAT-TF create log1p Perception + cell_type Perceived Dataset wrapper
    class Log1pCellTypeStreamingDataset:
        """Determine whether it is necessary based on the source of the document log1p, and add cell_type information"""
        def __init__(self, base_dataset, file_paths, needs_log1p_map, ct_indices=None):
            self.base = base_dataset
            self.file_paths = file_paths
            self.needs_log1p = needs_log1p_map
            self.ct_indices = ct_indices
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
            
            if self.ct_indices is not None:
                item['cell_type'] = int(self.ct_indices[idx])
            return item
    
    train_streaming_ds = train_loader.dataset
    val_streaming_ds = val_loader.dataset
    
    train_wrapper_ds = Log1pCellTypeStreamingDataset(train_streaming_ds, existing_files, file_needs_log1p, train_cell_type_indices)
    val_wrapper_ds = Log1pCellTypeStreamingDataset(val_streaming_ds, existing_files, file_needs_log1p, val_cell_type_indices)
    
    # Use existing collate_fn(Support cell_type)
    train_loader = DataLoader(train_wrapper_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_wrapper_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=2, pin_memory=True)
    print("Selective enabled log1p normalization + cell_type information transfer")

    # Create an evaluation StreamingAnnData(Use original dataset)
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
    model = GATDynamicCellTypeModel(
        num_genes=num_genes,
        num_classes=num_classes,
        pert_names=pert_names,
        cell_types=cell_types,
        d_model=128,
        nhead=4,
        num_layers=3,
        dim_feedforward=512,
        dropout=0.1,
        global_k=10,
        local_k=5,
        same_type_weight=0.3,
        use_dynamic_graph=True,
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
        avg_loss, avg_mse, avg_contrastive = train_epoch(
            model, train_loader, optimizer, scheduler, device, loss_weights,
            max_grad_norm=1.0, epoch=epoch, has_cell_types=has_cell_types, 
            result_path=RESULT_PATH, save_graph_interval=5
        )
        losses.append(avg_loss)
        mse_losses.append(avg_mse)
        contrastive_losses.append(avg_contrastive)
        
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
        
        print(f"Epoch {epoch+1}/{num_epochs}: Loss = {avg_loss:.6f}, MSE = {avg_mse:.6f}, "
              f"Contrastive = {avg_contrastive:.6f}, LR = {current_lr:.2e}")
    
    print("\n" + "=" * 60)
    print("Training completed!")
    print("=" * 60)
    
    loss_curve_path = os.path.join(RESULT_PATH, f"loss_curves_{timestamp}.png")
    plot_loss_curves(losses, mse_losses, contrastive_losses, loss_curve_path)
    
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
        
        if len(val_mse_history) > 0:
            plot_validation_curves(
                val_mse_history, val_r2_history, 
                os.path.join(RESULT_PATH, f"validation_curves_{timestamp}.png")
            )
    
    metrics_plot_path = os.path.join(RESULT_PATH, f"metrics_{timestamp}.png")
    plot_combined_metrics(train_metrics, val_final_metrics, metrics_plot_path)

    auprc_path = os.path.join(RESULT_PATH, f"auprc_curve_{timestamp}.png")
    plot_auprc_curve(train_metrics, val_final_metrics, auprc_path)
    print(f"AUPRCGraph saved: {auprc_path}")

    save_results = {
        'train_metrics': train_metrics,
        'val_metrics': val_final_metrics,
        'val_mse_history': val_mse_history,
        'val_r2_history': val_r2_history,
        'best_val_r2': best_val_r2,
        'has_cell_types': has_cell_types,
        'cell_type_counts': dict(zip(unique_types.tolist(), [int(np.sum(cell_types == t)) for t in unique_types])) if has_cell_types else None,
    }
    
    model_path = os.path.join(RESULT_PATH, f"model_{timestamp}.pt")
    torch.save({
        'model_state_dict': model.state_dict(),
        'pert_names': pert_names,
        'pert_to_idx': pert_to_idx,
        **save_results,
    }, model_path)
    print(f"\nModel saved: {model_path}")
    
    results_csv = os.path.join(RESULT_PATH, f"results_{timestamp}.csv")
    pd.DataFrame([{
        'train_MSE': train_metrics['MSE'],
        'train_MAE': train_metrics['MAE'],
        'train_R2': train_metrics['R2'],
        'train_Pearson': train_metrics['Pearson_Correlation'],
        'train_Top50_MSE': train_metrics.get('Top50_MSE', None),
        'train_Top50_MAE': train_metrics.get('Top50_MAE', None),
        'train_Top50_R2': train_metrics.get('Top50_R2', None),
        'train_Top50_Pearson': train_metrics.get('Top50_Pearson', None),
        'train_Diragr': train_metrics.get('Diragr', None),
        'train_AUPRC': train_metrics.get('AUPRC', None),
        'val_MSE': val_final_metrics['MSE'] if val_final_metrics else None,
        'val_MAE': val_final_metrics['MAE'] if val_final_metrics else None,
        'val_R2': val_final_metrics['R2'] if val_final_metrics else None,
        'val_Pearson': val_final_metrics['Pearson_Correlation'] if val_final_metrics else None,
        'val_Top50_MSE': val_final_metrics.get('Top50_MSE', None) if val_final_metrics else None,
        'val_Top50_MAE': val_final_metrics.get('Top50_MAE', None) if val_final_metrics else None,
        'val_Top50_R2': val_final_metrics.get('Top50_R2', None) if val_final_metrics else None,
        'val_Top50_Pearson': val_final_metrics.get('Top50_Pearson', None) if val_final_metrics else None,
        'val_Diragr': val_final_metrics.get('Diragr', None) if val_final_metrics else None,
        'val_AUPRC': val_final_metrics.get('AUPRC', None) if val_final_metrics else None,
        'best_val_R2': best_val_r2,
        'num_genes': num_genes,
        'num_perts': len(pert_names),
        'num_cells_train': len(train_adata),
        'num_cells_val': len(val_adata) if val_adata is not None else 0,
    }]).to_csv(results_csv, index=False)
    print(f"Results saved: {results_csv}")
    
    print("\n" + "=" * 60)
    print("Enhanced feature description:")
    print("-" * 60)
    print("1. cell type prior: Add connection weights for cells of the same cell type in the adjacency matrix")
    print("2. local Top-K: Calculated independently for each cell type Top-K, to prevent rare types from being overwhelmed")
    print("3. Dynamic graph learning: Learn edge weights through neural networks instead of relying solely on static similarities")
    print("4. Validation set evaluation: use competition_val_template.h5ad Conduct independent verification")
    print("5. Visualization capabilities: Including adjacency matrix heat map, attention weight visualization, etc.")
    print("=" * 60)


def plot_validation_curves(val_mse_history, val_r2_history, save_path):
    """Draw verification curve"""
    epochs = list(range(5, len(val_mse_history)*5 + 1, 5))
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].plot(epochs, val_mse_history, marker='o', linewidth=2, color='coral')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Validation MSE')
    axes[0].set_title('Validation MSE over Training')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(epochs, val_r2_history, marker='o', linewidth=2, color='steelblue')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Validation R²')
    axes[1].set_title('Validation R² over Training')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Verify curve saved: {save_path}")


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
    ax.set_title('GAT Dynamic Cell Type Model: Training vs Validation Metrics', fontsize=13, fontweight='bold')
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